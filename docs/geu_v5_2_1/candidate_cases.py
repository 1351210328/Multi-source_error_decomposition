"""Bounded v5.2.1 parameter-design entry, returning the original G/E/R truth schema."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent / "geu_v5"), str(ROOT.parent / "geu_v5_2")]
from geu_v5.installation import (LOADS, LOAD_COM, TOOL_FIXTURE_KG, TOOL_FIXTURE_COM_M,
                                 deform, load_screen, rigid)
from geu_v5.mass import aggregate_mass, flange_point, inspect_mass, require_complete_mass
from geu_v5.physics import labels_from_states
from asset_catalog import compile_chain
from observations import labels, recover
from field_sampling import sample
from geometry import ALPHAS, BETAS, perturb_scaled, sample_z
from elastic_candidate import stiffness, torque_envelope
from r_candidate import candidate_field
from payload_supplement import candidate_rating

LEVELS = ("low", "mid", "high")


@dataclass
class Installation:
    model: str
    signature: str
    slot: int
    chain: dict
    limits: np.ndarray
    mass: np.ndarray
    com: np.ndarray
    rating: float
    bound: np.ndarray
    z: np.ndarray
    elastic_seed: int


def setup_candidate(model, group, stage, slot, *, historical_payload_only=False):
    if group["path"] != model["path"] or stage["source_sha256"] != model["audit"]["sha"]:
        raise ValueError("Asset is not the pinned representative")
    chain = compile_chain(model)
    rows, terms = inspect_mass(model, stage)
    require_complete_mass(rows, terms)
    tool = flange_point("bounded-fixed-tool", TOOL_FIXTURE_KG, TOOL_FIXTURE_COM_M, chain["flange"])
    mass, com = aggregate_mass([*terms, tool])
    rating = candidate_rating(model,group,stage,historical_only=historical_payload_only)
    bound = torque_envelope(chain, mass, com, LOADS.max()*rating, np.linalg.norm(LOAD_COM,axis=1).max())
    identity = group["signature"]
    # Independent streams for G/E; common random numbers only within paired scenarios.
    import hashlib
    entropy = int.from_bytes(hashlib.sha256(identity.encode("utf8")).digest()[:8], "big")
    seeds = np.random.SeedSequence([10521, entropy, slot]).spawn(2)
    return Installation(model["label"], identity, slot, chain, np.deg2rad(np.asarray(model["audit"]["limits"],float)),
                        mass, com, rating, bound, sample_z(seeds[0]), int(seeds[1].generate_state(1)[0]))


def ge_case(case, q, g_level="mid", e_level="mid", compliance_axis=None, *, endpoint_audit=False):
    """Shapley labels from four states with the candidate G and E parameters."""
    c = case.chain
    g_index = LEVELS.index(g_level)
    before, tool = perturb_scaled(c, case.z, ALPHAS[g_index], BETAS[g_index])
    k = stiffness(case.bound, np.random.default_rng(case.elastic_seed), e_level)
    if compliance_axis is not None:
        if compliance_axis not in range(6):
            raise ValueError("Invalid compliance intervention")
        k[compliance_axis] /= 1.10
    t00 = np.repeat(rigid(q, c, c["before"])[:, None], 6, axis=1)
    t10 = np.repeat((rigid(q, c, before) @ tool)[:, None], 6, axis=1)
    t01, d0, s0 = deform(q,c,c["before"],case.mass,case.com,case.rating,k,check_stability=True)
    f11, d1, s1 = deform(q,c,before,case.mass,case.com,case.rating,k,check_stability=True)
    states = np.stack((t00,t10,t01,f11 @ tool),axis=-3)
    v,g,e = labels_from_states(states)
    closure = np.max(np.abs(g+e-v[...,3,:]+v[...,0,:]))
    commanded = np.broadcast_to(q[:, None], d0.shape)
    legal = True
    for angles, arm in ((commanded,c["before"]),(commanded,before),
                        (commanded+d0,c["before"]),(commanded+d1,before)):
        screen, _ = load_screen(case.model, c, angles, arm, case.rating)
        legal &= bool(screen.all() and np.all(angles>=case.limits[:,0]) and np.all(angles<=case.limits[:,1]))
    dmax = np.maximum(np.abs(d0).max(axis=(0,1)), np.abs(d1).max(axis=(0,1)))
    margin = min(s["scaled_tangent_min_eigenvalue"] for s in (s0,s1))
    residual = max(s["normalized_residual"] for s in (s0,s1))
    good = legal and closure < 1e-8 and margin>0 and residual <= 1e-10 and dmax.max()<.01
    diagnostics = dict(status="PASS" if good else "FAIL", legal_all_states=legal,
                       tangent_scaled_min=margin, equilibrium_residual_max_rad=residual,
                       closure_max_mm_or_rad=closure, dmax_per_joint_rad=dmax, k_nm_rad=k)
    if endpoint_audit:
        changed = dict(c, before=before)
        tilted_bound = torque_envelope(changed,case.mass,case.com,LOADS.max()*case.rating,
                                       np.linalg.norm(LOAD_COM,axis=1).max())
        diagnostics.update(position_states_m=states[...,:3,3],perturbed_bound_nm=tilted_bound,
                           nominal_peak_utilization=np.max(np.abs(d0*k)/case.bound),
                           perturbed_peak_utilization=np.max(np.abs(d1*k)/tilted_bound))
    return t00,g,e,diagnostics


def realization(case, q400, modes, r_level="mid", length="mid", correlation="independent"):
    if len(q400) != 400:
        raise ValueError("Each installation sweep must be drawn on its complete 400-configuration grid")
    spec = candidate_field(r_level, length, correlation)
    return sample(q400,case.limits,modes,spec,global_seed=10522,representative=case.signature,slot=case.slot)


def bounded_observations(case, q400, modes, g_level="mid", e_level="mid", r_level="mid",
                         length="mid", correlation="independent"):
    t00, g, e, diagnostics = ge_case(case, q400, g_level, e_level)
    field = realization(case, q400, modes, r_level, length, correlation)
    truth, poses = labels(t00,g,e,field)
    reconstruction = float(np.max(np.abs(recover(t00,poses)-truth["total"])))
    diagnostics["reconstruction_max_mm_or_rad"] = reconstruction
    if reconstruction >= 1e-8:
        diagnostics["status"] = "FAIL"
    return truth, diagnostics

