"""Public-input simulation bridge. The held-out rows never contribute measurements to conditioning."""

import hashlib
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .geometry import chain

BUDGETS = (8, 16, 32, 64, 128, 256)
PROFILES = (
    "full",
    "mixed",
    "scene_hidden",
    "position_only",
    "orientation_hidden",
    "load_hidden",
)


def ten(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)


def stable(*s):
    return int.from_bytes(hashlib.sha256(repr(s).encode()).digest()[:8], "little")


def nominal(q, p, quat, flange, flange_quat, scene):
    size = len(q)
    for name, value, width in (
        ("commanded joints", q, 6),
        ("nominal TCP position", p, 3),
        ("nominal TCP attitude", quat, 4),
        ("flange position", flange, 3),
        ("flange attitude", flange_quat, 4),
    ):
        value = np.asarray(value, dtype=float)
        if value.shape != (size, width) or not np.isfinite(value).all():
            raise ValueError("Missing or invalid " + name)
        if width == 4 and not np.allclose(
            np.linalg.norm(value, axis=1), 1.0, atol=2e-4
        ):
            raise ValueError("Invalid quaternion for " + name)
    reach = float(scene["robot_nominal"]["reach_reference_mm"])
    rating = float(scene["robot_nominal"]["rated_payload_kg"])
    ax, o, base, has, link_frames = chain(torch.deg2rad(ten(q)), ten(p) / 1000.0, scene)
    if not has:
        raise ValueError("Nominal six-axis geometry required")
    from .geometry import quat_rot

    return dict(
        q=ten(q),
        p=ten(p),
        quat=ten(quat),
        flange=ten(flange),
        fr=quat_rot(ten(flange_quat)),
        axes=ax,
        origins=1000 * o,
        link_frames=link_frames,
        xyz=(ten(p) - 1000 * base) / reach,
        reach=reach,
        rating=rating,
    )


def make_scene(arrays, meta, robot):
    if any(
        k in meta
        for k in (
            "installation_euler_scene_deg",
            "installation_rotation_wxyz",
            "installation_rotation_scene_deg",
            "installation_rotation_deg",
            "mount_yaw",
            "joint1_original_bias",
        )
    ):
        raise ValueError("Unexpected independent installation rotation")
    bp = np.asarray(meta["nominal_base_position_scene_mm"], float)
    bq = np.asarray(meta["nominal_base_quaternion_wxyz"], float)
    if (
        bp.shape != (3,)
        or bq.shape != (4,)
        or not np.allclose(bp, 0, rtol=0, atol=1e-9)
        or not np.allclose(abs(bq), [1, 0, 0, 0], rtol=0, atol=1e-9)
    ):
        raise ValueError("New nominal installation must coincide with the world datum")
    a = arrays
    pose = np.asarray(a["row_pose"], int)
    mass = np.asarray(a["row_mass"], int)
    q = a["q_cmd_deg"]
    p = a["target_position_mm"]
    rot = a["target_quat_wxyz"]
    info = {
        "robot_nominal": robot,
        "coordinate_system": {
            "nominal_base_orientation_wxyz": meta["nominal_base_quaternion_wxyz"],
            "nominal_base_position_mm": meta["nominal_base_position_scene_mm"],
        },
    }
    geom = nominal(
        q,
        p,
        rot,
        a.get("nominal_flange_position_mm", p),
        a.get("nominal_flange_quat_wxyz", rot),
        info,
    )
    if "observed_rotvec_deg" in a:
        oa = np.asarray(a["observed_rotvec_deg"])
    elif "observed_quat_wxyz" in a:
        qm = np.asarray(a["observed_quat_wxyz"])
        oa = (
            Rotation.from_quat(qm[:, [1, 2, 3, 0]])
            * Rotation.from_quat(rot[pose][:, [1, 2, 3, 0]]).inv()
        ).as_rotvec(degrees=True)
    else:
        raise KeyError(
            "Observed orientation is required in simulated observation stream"
        )
    if oa.shape == (len(q), len(a["masses_kg"]), 3):
        oa = oa[pose, mass]
    if oa.shape != (len(pose), 3):
        raise ValueError("Bad observation angle data")
    y = np.c_[np.asarray(a["observed_position_mm"]) - p[pose], oa]
    truth = np.concatenate(
        [a["source_position_mm"], a["source_orientation_deg"]], axis=-1
    )
    m = np.array(a["masses_kg"])
    groupperm = np.random.default_rng(
        stable("exchangeable loads", meta.get("scene_id", ""))
    ).permutation(len(m))
    con = np.r_[
        meta["installation_translation_scene_mm"],
        meta["joint_offset_deg"],
        meta["joint_compliance_rad_per_nm"],
    ]
    com = np.broadcast_to(np.asarray(meta["payload_com_flange_mm"]), (len(m), 3)).copy()
    return dict(
        geom=geom,
        pose=pose,
        mass=mass,
        masses=m,
        com=com,
        group=groupperm[mass],
        observation=y,
        truth=truth,
        theta=con,
    )


def subsets(scene, budget, seed=1):
    pose = scene["pose"]
    mass = scene["mass"]
    q = scene["geom"]["q"].numpy()
    parent = list(range(len(q)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in cKDTree(q).query_pairs(0.5, p=np.inf):
        parent[root(i)] = root(j)
    group = np.array([root(i) for i in range(len(q))])
    rng = np.random.default_rng(seed)
    aa, bb = np.array_split(rng.permutation(np.unique(group)), 2)
    out = []
    for train, test in ((aa, bb), (bb, aa)):
        poses = [rng.choice(np.flatnonzero(group == g)) for g in rng.permutation(train)]
        avail = []
        for i in poses:
            rows = []
            for k in rng.permutation(np.unique(mass[pose == i])):
                rows.append(rng.choice(np.flatnonzero((pose == i) & (mass == k))))
            avail.append(rows)
        support = [
            x[k] for k in range(max(map(len, avail))) for x in avail if k < len(x)
        ][:budget]
        if len(support) != budget:
            raise ArithmeticError("Insufficient distinct support conditions")
        out.append((np.array(support), np.flatnonzero(np.isin(group[pose], test))))
    return out


def select(geom, ids, group, kg, kg_mask, com, com_mask):
    row = {k: v[ids] for k, v in geom.items() if torch.is_tensor(v)}
    row.update(
        group=torch.as_tensor(group, dtype=torch.long),
        kg=ten(kg),
        kg_mask=ten(kg_mask),
        com=ten(com),
        com_mask=ten(com_mask),
    )
    return row


def pack(theta, mask, geom, s, q, y, am):
    y = np.asarray(y, dtype=float)
    am = np.asarray(am, dtype=bool)
    if (
        len(s["q"]) < 1
        or len(q["q"]) < 1
        or y.shape != (len(s["q"]), 6)
        or am.shape != (len(s["q"]),)
    ):
        raise ValueError("Empty or incomplete support/query episode")
    if not np.isfinite(y[:, :3]).all() or not np.isfinite(y[am, 3:]).all():
        raise ValueError("Missing observed support pose")
    return dict(
        theta=ten(np.where(mask, theta, 0.0)),
        mask=ten(mask),
        reach=geom["reach"],
        rating=geom["rating"],
        support=s,
        query=q,
        observed=ten(y),
        angle_mask=ten(am),
    )


def episode(scene, support_ids, query_ids, profile, seed=1):
    if profile not in PROFILES:
        raise ValueError("Unknown visibility profile")
    if set(scene["pose"][support_ids]).intersection(scene["pose"][query_ids]):
        raise ValueError("Query pose overlaps support pose")
    rng = np.random.default_rng(seed)
    mask = np.ones(15, bool)
    kg = np.ones(len(scene["masses"]), bool)
    com = np.ones((len(kg), 3), bool)
    if profile in ("position_only", "scene_hidden"):
        mask[:] = False
    if profile in ("position_only", "load_hidden"):
        kg[:] = False
        com[:] = False
    if profile == "mixed":
        mask = rng.random(15) > 0.5
        kg = rng.random(len(kg)) > 0.5
        com = rng.random(com.shape) > 0.5
    am = np.ones(len(support_ids), bool)
    if profile in ("position_only", "orientation_hidden"):
        am[:] = False
    if profile == "mixed":
        am = rng.random(len(am)) > 0.5

    def part(ix):
        i = scene["pose"][ix]
        m = scene["mass"][ix]
        group = (
            np.full(len(ix), -1, dtype=int)
            if profile == "position_only"
            else scene["group"][ix]
        )
        return select(
            scene["geom"],
            i,
            group,
            np.where(kg[m], scene["masses"][m], 0.0),
            kg[m],
            np.where(com[m], scene["com"][m], 0.0),
            com[m],
        )

    sy = scene["observation"][support_ids].copy()
    sy[~am, 3:] = 0.0
    labels = ten(scene["truth"][scene["pose"][query_ids], scene["mass"][query_ids]])
    return pack(
        scene["theta"], mask, scene["geom"], part(support_ids), part(query_ids), sy, am
    ), labels
