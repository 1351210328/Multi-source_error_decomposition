"""Explicit-parameter v5.3.1 G/E/R generation entry.

This module deliberately lives beside the v5.3.1 audit.  Historical v5.2.1
``ge_case`` remains available for replay, while all new calibration and
validation calls must pass a validated protocol object to ``ge_case`` below.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V521 = ROOT / "docs" / "geu_v5_2_1"
V52 = ROOT / "docs" / "geu_v5_2"
V5 = ROOT / "docs" / "geu_v5"
sys.path[:0] = [str(V521), str(V52), str(V5)]

from candidate_cases import setup_candidate  # noqa: E402
from elastic_candidate import E_DESIGN  # noqa: E402
from geometry import perturb_scaled  # noqa: E402
from geu_v5.installation import LOADS, LOAD_COM, LOAD_SCREEN, deform, load_screen, rigid  # noqa: E402
from geu_v5.physics import labels_from_states  # noqa: E402


REQUIRED = (
    "alpha",
    "beta_rad",
    "dref_rad",
    "e_installation_common_log_half_width",
    "e_joint_log_half_width",
    "r_translation_reference_mm",
    "r_rotation_rad",
    "r_gamma",
    "r_size_clip_min",
    "r_size_clip_max",
    "r_reference_length_m",
)


def load_protocol(path: str | Path) -> dict:
    """Read and validate the single authoritative v5.3.1 protocol.

    The function intentionally rejects missing or legacy field names.  This
    prevents a caller from silently falling back to v5.2.1 ``mid`` defaults.
    """
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    params = data.get("parameters", data)
    missing = [key for key in REQUIRED if key not in params]
    if missing:
        raise ValueError(f"Protocol is missing explicit parameters: {missing}")
    if any(not np.isfinite(float(params[key])) for key in REQUIRED):
        raise ValueError("Protocol parameters must be finite")
    if not 0 < float(params["alpha"]) < 0.01:
        raise ValueError("alpha must be a positive dimensionless scale")
    if not 0 < float(params["beta_rad"]) < 0.1:
        raise ValueError("beta_rad must be a positive angle in radians")
    if not 0 < float(params["dref_rad"]) < 0.1:
        raise ValueError("dref_rad must be a positive reference deflection")
    for key in ("e_installation_common_log_half_width", "e_joint_log_half_width"):
        if float(params[key]) < 0:
            raise ValueError(f"{key} must be non-negative")
    if float(params["r_translation_reference_mm"]) <= 0:
        raise ValueError("r_translation_reference_mm must be positive")
    if float(params["r_rotation_rad"]) <= 0:
        raise ValueError("r_rotation_rad must be positive")
    if float(params["r_reference_length_m"]) <= 0:
        raise ValueError("r_reference_length_m must be positive")
    if float(params["r_size_clip_min"]) <= 0 or float(params["r_size_clip_max"]) < float(params["r_size_clip_min"]):
        raise ValueError("R size clipping bounds are invalid")
    if not 0 <= float(params["r_gamma"]):
        raise ValueError("r_gamma must be non-negative")
    r = data.get("R", {})
    lengths = tuple(float(x) for x in r.get("length", ()))
    if len(lengths) != 6 or not all(x > 0 and np.isfinite(x) for x in lengths):
        raise ValueError("R.length must contain six positive finite ARD lengths")
    if r.get("kernel") != "matern32":
        raise ValueError("v5.3.1 requires the Matérn 3/2 R kernel")
    return data


def protocol_parameters(protocol: dict) -> dict:
    """Return the explicit scalar mapping consumed by all validation code.

    This helper intentionally performs no fallback to historical v5.2.1
    defaults.  Callers should load a protocol through :func:`load_protocol`
    first, then use this mapping to avoid spelling mismatches between the JSON
    protocol and generation functions.
    """
    params = protocol.get("parameters", protocol)
    required = set(REQUIRED)
    missing = sorted(required.difference(params))
    if missing:
        raise ValueError(f"Protocol is missing explicit parameters: {missing}")
    return {
        "alpha": float(params["alpha"]),
        "beta_rad": float(params["beta_rad"]),
        "dref_rad": float(params["dref_rad"]),
        "e_installation_common_log_half_width": float(params["e_installation_common_log_half_width"]),
        "e_joint_log_half_width": float(params["e_joint_log_half_width"]),
        "r_translation_reference_mm": float(params["r_translation_reference_mm"]),
        "r_rotation_rad": float(params["r_rotation_rad"]),
        "r_gamma": float(params["r_gamma"]),
        "r_size_clip_min": float(params["r_size_clip_min"]),
        "r_size_clip_max": float(params["r_size_clip_max"]),
        "r_reference_length_m": float(params["r_reference_length_m"]),
        "r_length": tuple(float(x) for x in protocol["R"]["length"]),
    }


def protocol_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _stiffness(case, params: dict) -> np.ndarray:
    """Draw installation-fixed positive stiffness using explicit dref."""
    bound = np.asarray(case.bound, dtype=float)
    rng = np.random.default_rng(case.elastic_seed)
    common = float(params["e_installation_common_log_half_width"])
    joint = float(params["e_joint_log_half_width"])
    shared = rng.uniform(-1.0, 1.0) * common
    local = rng.uniform(-1.0, 1.0, 6) * joint
    return bound / float(params["dref_rad"]) * np.exp(shared + local)


def ge_case(case, q: np.ndarray, protocol: dict, *, compliance_axis=None,
            endpoint_audit=False, return_states=False):
    """Evaluate G/E four states with every parameter supplied by ``protocol``."""
    params = protocol["parameters"]
    for key in REQUIRED:
        if key not in params:
            raise ValueError(f"Missing explicit parameter {key}")
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[1] != 6:
        raise ValueError("q must have shape (n, 6)")
    c = case.chain
    before, tool = perturb_scaled(c, case.z, float(params["alpha"]),
                                   float(params["beta_rad"]))
    k = _stiffness(case, params)
    if compliance_axis is not None:
        if compliance_axis not in range(6):
            raise ValueError("Invalid compliance intervention")
        k[compliance_axis] /= 1.10
    t00 = np.repeat(rigid(q, c, c["before"])[:, None], 6, axis=1)
    t10 = np.repeat((rigid(q, c, before) @ tool)[:, None], 6, axis=1)
    t01, d0, s0 = deform(q, c, c["before"], case.mass, case.com,
                         case.rating, k, check_stability=True)
    f11, d1, s1 = deform(q, c, before, case.mass, case.com,
                         case.rating, k, check_stability=True)
    states = np.stack((t00, t10, t01, f11 @ tool), axis=-3)
    v, g, e = labels_from_states(states)
    closure = np.max(np.abs(g + e - v[..., 3, :] + v[..., 0, :]))
    commanded = np.broadcast_to(q[:, None], d0.shape)
    legal = True
    load_screen_available = case.model in LOAD_SCREEN
    for angles, arm in ((commanded, c["before"]), (commanded, before),
                        (commanded + d0, c["before"]),
                        (commanded + d1, before)):
        if load_screen_available:
            screen, _ = load_screen(case.model, c, angles, arm, case.rating)
            legal &= bool(screen.all())
        legal &= bool(np.all(angles >= case.limits[:, 0])
                      and np.all(angles <= case.limits[:, 1]))
    dmax = np.maximum(np.abs(d0).max(axis=(0, 1)),
                      np.abs(d1).max(axis=(0, 1)))
    margin = min(s["scaled_tangent_min_eigenvalue"] for s in (s0, s1))
    residual = max(s["normalized_residual"] for s in (s0, s1))
    good = (legal and closure < 1e-8 and margin > 0 and residual <= 1e-10
            and dmax.max() < .01)
    diagnostics = dict(
        status="PASS" if good else "FAIL",
        legal_all_states=legal,
        tangent_scaled_min=float(margin),
        equilibrium_residual_max_rad=float(residual),
        closure_max_mm_or_rad=float(closure),
        dmax_per_joint_rad=dmax.tolist(),
        k_nm_rad=k.tolist(),
        alpha=float(params["alpha"]),
        beta_rad=float(params["beta_rad"]),
        dref_rad=float(params["dref_rad"]),
        load_screen_available=load_screen_available,
    )
    if endpoint_audit:
        changed = dict(c, before=before)
        tilted_bound = case.bound
        diagnostics.update(
            position_states_m=states[..., :3, 3].tolist(),
            perturbed_bound_nm=np.asarray(tilted_bound).tolist(),
            nominal_peak_utilization=float(np.max(np.abs(d0 * k) / case.bound)),
            perturbed_peak_utilization=float(np.max(np.abs(d1 * k) / tilted_bound)),
        )
    if return_states:
        return t00, g, e, diagnostics, states
    return t00, g, e, diagnostics


def bounded_observations(case, q400, modes, protocol, r_field):
    """Generate one complete R field after explicit G/E evaluation."""
    if len(q400) != 400:
        raise ValueError("Each validation installation must use 400 configurations")
    from observations import labels, recover  # local path is v5.2_1-compatible
    t00, g, e, diagnostics = ge_case(case, q400, protocol)
    truth, poses = labels(t00, g, e, r_field)
    reconstruction = float(np.max(np.abs(recover(t00, poses) - truth["total"])))
    diagnostics["reconstruction_max_mm_or_rad"] = reconstruction
    if reconstruction >= 1e-8:
        diagnostics["status"] = "FAIL"
    return truth, diagnostics

