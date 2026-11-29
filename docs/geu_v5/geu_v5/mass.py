"""Rigid mass topology and SI first moments for the v5 static solver."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class MovingMass:
    path: str
    owner: int
    mass_kg: float
    com_owner_m: np.ndarray


def _frame(data, meters_per_unit):
    t, q = data
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat(q, scalar_first=True).as_matrix()
    out[:3, 3] = np.asarray(t) * meters_per_unit
    return out


def _valid_properties(mass, com):
    return (isinstance(mass, (int, float)) and not isinstance(mass, bool) and
            np.isfinite(mass) and mass > 0 and isinstance(com, (list, tuple)) and
            len(com) == 3 and np.asarray(com).dtype.kind in "iuf" and np.isfinite(com).all())


def inspect_mass(model, supplemental=None):
    """Return authored fixed-graph witnesses and all unresolved body decisions.

    Snapshot-only rows are conservative diagnostics. A nonfixed accessory
    requires a separately verified locked configuration with measured poses.
    """
    usd = model["usd"]
    unit = usd["meters_per_unit"]
    kg = None if supplemental is None else supplemental["kilograms_per_unit"]
    if not np.isfinite(unit) or unit <= 0 or kg is not None and (not np.isfinite(kg) or kg <= 0):
        raise ValueError("Invalid stage units")
    extra = {} if supplemental is None else supplemental["bodies"]
    if supplemental is not None:
        if supplemental.get("source_sha256",model.get("asset_sha256")) != model.get("asset_sha256"):
            raise ValueError("Stage evidence is bound to a different USD asset")
        if supplemental.get("meters_per_unit",unit) != unit:
            raise ValueError("Stage units differ from the baseline transform chain")
    authored = {p["path"]: p for p in model["body_properties"]}
    if len(authored) != len(model["body_properties"]):
        raise ValueError("Duplicate RigidBodyAPI path")
    if supplemental is not None and set(authored) != set(extra):
        raise ValueError("Composed RigidBodyAPI inventory differs from v5 snapshot")
    graph = defaultdict(list)
    for j in usd["fixed"]:
        a, b = j["body0"], j["body1"]
        transform = _frame(j["frame0"], unit) @ np.linalg.inv(_frame(j["frame1"], unit))
        graph[a].append((b, transform))
        graph[b].append((a, np.linalg.inv(transform)))
    owners = {}
    anchors = [usd["base"]] + [a["body1"] for a in usd["axes"]]
    for owner, anchor in enumerate(anchors, -1):
        queue = deque([(anchor, np.eye(4))])
        while queue:
            path, tf = queue.popleft()
            if path in owners:
                i, prior = owners[path]
                if owner != i or not np.allclose(tf, prior, rtol=0, atol=1e-7):
                    raise ValueError(f"Inconsistent or ambiguous fixed transform for {path}")
                continue
            owners[path] = (owner, tf)
            queue.extend((p, tf @ edge) for p, edge in graph[path] if p not in owners or p != anchor)
    rows, terms = [], []
    for path, body in authored.items():
        meta = extra.get(path, {})
        owner, tf = owners.get(path, (None, None))
        mass, center = body["Mass"], body["CenterOfMass"]
        row = dict(path=path, owner=owner, owner_anchor=anchors[owner+1] if owner is not None else None,
                   affected_joints=list(range(1,owner+2)) if owner is not None else None,
                   fixed_satellite=owner is not None and path != anchors[owner+1],
                   mass_stage=mass, com_local_stage=center, stage_m=unit, stage_kg=kg,
                   independent_rigid_api=True, usd_inertia=body.get("DiagonalInertia"),
                   collision_prims=meta.get("collision_prims"), independent_mass_opinions=meta.get("owned_mass_opinions"),
                   world_scale=meta.get("scale"),
                   local_to_owner_m=None if tf is None else tf.tolist(),
                   mass_kg=None, com_owner_m=None)
        if meta.get("rigid_enabled") is False:
            decision = "excluded_disabled"
        elif owner == -1:
            decision = "excluded_static_base"
        elif owner is None:
            decision = "blocked_attachment_state"
        elif meta.get("kinematic") is True:
            decision = "blocked_kinematic_motion"
        elif meta.get("scale") is not None and not np.allclose(meta["scale"],1.,rtol=0,atol=1e-6):
            decision = "blocked_scaled_rigid_frame"
        elif not _valid_properties(mass, center):
            decision = "blocked_mass_or_com"
        else:
            # In a separate enabled rigid body, descendant collider MassAPI
            # opinions belong to that rigid body. Its authored mass is the
            # effective aggregate and is counted once.
            center_owner = tf[:3, :3] @ (np.asarray(center) * unit) + tf[:3, 3]
            mass_kg = mass * (kg if kg is not None else 1.)
            terms.append(MovingMass(path, owner, mass_kg, center_owner))
            row.update(mass_kg=mass_kg, com_owner_m=center_owner.tolist())
            decision = "included_authored" if kg is not None else "included_kg_fixture_assumption"
        row["decision"] = decision
        rows.append(row)
    return rows, terms


def require_complete_mass(rows, terms):
    issues = [r["path"] for r in rows if r["decision"] not in
              {"included_authored", "excluded_disabled", "excluded_static_base"}]
    if issues:
        raise ValueError(f"Unresolved motion mass or stage evidence: {issues}")
    if {t.owner for t in terms} != set(range(6)):
        raise ValueError("Effective mass is missing for one or more motion groups")
    return aggregate_mass(terms)


def aggregate_mass(terms):
    """Return mass and first-moment centroid in the six owner frames."""
    mass = np.zeros(6)
    first = np.zeros((6, 3))
    seen = set()
    for term in terms:
        if (term.path in seen or not 0 <= term.owner < 6 or not np.isfinite(term.mass_kg) or
                term.mass_kg <= 0 or np.shape(term.com_owner_m) != (3,) or not np.isfinite(term.com_owner_m).all()):
            raise ValueError("Duplicate or invalid moving mass")
        seen.add(term.path)
        mass[term.owner] += term.mass_kg
        first[term.owner] += term.mass_kg * term.com_owner_m
    return mass, np.divide(first,mass[:,None],out=np.zeros_like(first),where=mass[:,None]>0)


def flange_point(path, mass, com_flange, owner_to_flange):
    """A separately installed fixed tool, expressed as a terminal-owner mass."""
    com = owner_to_flange[:3, :3] @ com_flange + owner_to_flange[:3, 3]
    return MovingMass(path, 5, mass, com)


def explicit_torques(bodies, directions, origins, terms, gravity):
    result = np.zeros(origins.shape[:-1])
    for term in terms:
        frame = bodies[...,term.owner,:,:]
        center = frame[...,:3,:3] @ term.com_owner_m + frame[...,:3,3]
        js = slice(term.owner+1)
        arm = center[...,None,:] - origins[...,js,:]
        torque = np.cross(arm, term.mass_kg * np.asarray(gravity))
        result[...,js] += np.sum(directions[...,js,:] * torque, axis=-1)
    return result


def potential_energy(bodies, terms, gravity):
    """Independent scalar energy for the static minimization and FD oracle."""
    g = np.asarray(gravity)
    total = np.zeros(bodies.shape[:-3])
    for term in terms:
        frame = bodies[...,term.owner,:,:]
        center = frame[...,:3,:3] @ term.com_owner_m + frame[...,:3,3]
        total -= term.mass_kg * (center @ g)
    return total

