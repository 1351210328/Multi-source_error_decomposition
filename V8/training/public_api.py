"""Inference from field/value/mask JSON. Only declared nominal geometry and support metrology enter."""

import json
from pathlib import Path
import numpy as np
import torch
from . import data
from .bridge import nominal, select, pack
from .model import load_model, predict
from .mechanics import scale_flex
from .support_dispersion import support_variance
from .geometry import qlog, relative_wxyz


def optional(f, width):
    k = np.broadcast_to(np.asarray(f["observed_mask"], bool), (width,))
    if not k.any():
        return np.zeros(width), k
    raw = np.broadcast_to(np.asarray(f.get("value"), dtype=float), (width,))
    if not np.isfinite(raw[k]).all():
        raise ValueError("Missing value declared observed")
    return np.where(k, raw, 0), k


def adapt(public):
    scene = public["scene"]
    cs = scene["coordinate_system"]
    if cs["output_frame"] not in ("world", "scene", "world_frame"):
        raise ValueError("Provide data in a declared fixed world reference")
    if "installation_rotation_wxyz" in scene:
        old, visible = optional(scene["installation_rotation_wxyz"], 4)
        if visible.any():
            raise ValueError("Independent installation rotation is outside this model")
    s = public["support"]
    q = public["query"]
    rows = s + q
    if not s or not q:
        raise ValueError("Nonempty support and query required")
    for x in rows:
        if (
            len(x["command_joint_deg"]) != 6
            or not x["target_pose"].get("orientation_available", True)
            or not x["target_pose"].get("position_available", True)
        ):
            raise ValueError("Incomplete mandatory commands")
    if any(
        any(
            k in x
            for k in (
                "total_position_error_mm",
                "actual_orientation_wxyz",
                "total_orientation_rotvec_deg",
                "measured_position_mm",
                "contributions",
            )
        )
        for x in q
    ):
        raise ValueError("Query observation is forbidden")
    poses = [x["target_pose"] for x in rows]
    fl = [x.get("nominal_flange_pose", x["target_pose"]) for x in rows]

    def get(x, k):
        return np.asarray([i[k] for i in x], dtype=float)

    angle = get(rows, "command_joint_deg")
    p = get(poses, "position_mm")
    rot = get(poses, "orientation_wxyz")
    if (
        angle.shape != (len(rows), 6)
        or p.shape != (len(rows), 3)
        or rot.shape != (len(rows), 4)
        or not all(np.isfinite(z).all() for z in (angle, p, rot))
        or not np.allclose(np.linalg.norm(rot, axis=1), 1.0, atol=2e-4)
    ):
        raise ValueError("Invalid nominal pose")
    geo = nominal(
        angle, p, rot, get(fl, "position_mm"), get(fl, "orientation_wxyz"), scene
    )
    keys = (
        "installation_translation_mm",
        "joint_offset_deg",
        "joint_compliance_rad_per_nm",
    )
    values, masks = zip(*(optional(scene[key], w) for key, w in zip(keys, (3, 6, 6))))
    theta = np.concatenate(values)
    mask = np.concatenate(masks)
    fields = public.get("load_groups", {})
    names = {g: i for i, g in enumerate(fields)}
    missing = {"observed_mask": False}
    empty = {"mass_kg": missing, "com_flange_mm": missing}
    kgs = []
    cms = []
    tokens = []
    for row in rows:
        token = row.get("load_group")
        if token not in (None, "unknown_all") and token not in fields:
            raise ValueError("Undeclared load group")
        visible = bool(
            row.get("load_group_observed", token not in (None, "unknown_all"))
        )
        if visible and token in (None, "unknown_all"):
            raise ValueError("Missing group declared observed")
        field = fields.get(token, empty)
        kgs.append(optional(row.get("mass_kg", field["mass_kg"]), 1))
        cms.append(optional(row.get("com_flange_mm", field["com_flange_mm"]), 3))
        tokens.append(names[token] if visible else -1)
    kg, km = zip(*kgs)
    com, cm = zip(*cms)

    def sub(ids):
        g = np.asarray(tokens)[ids]
        return select(
            geo,
            ids,
            g,
            np.array(kg)[ids, 0],
            np.array(km)[ids, 0],
            np.array(com)[ids],
            np.array(cm)[ids],
        )

    obs = []
    am = []
    for row in s:
        err = row.get("total_position_error_mm")
        if err is None:
            err = np.array(row["measured_position_mm"]) - np.asarray(
                row["target_pose"]["position_mm"]
            )
        err = np.asarray(err, dtype=float)
        if err.shape != (3,) or not np.isfinite(err).all():
            raise ValueError("Missing mandatory support position")
        orient = np.zeros(3)
        f = row.get("actual_orientation_wxyz", {"observed_mask": 0})
        qm, flag = optional(f, 4)
        if flag.any() and not flag.all():
            raise ValueError("Partial quaternion unsupported")
        if flag.all():
            if not np.isclose(np.linalg.norm(qm), 1, atol=2e-4):
                raise ValueError("Invalid support orientation")
            aq = torch.as_tensor(qm)
            target = aq.new_tensor(row["target_pose"]["orientation_wxyz"])
            orient = torch.rad2deg(qlog(relative_wxyz(aq, target))).numpy()
        available = bool(flag.all())
        if "total_orientation_rotvec_deg" in row:
            alt, ok = optional(row["total_orientation_rotvec_deg"], 3)
            if ok.any() and not ok.all():
                raise ValueError("Partial total orientation rotation unsupported")
            if ok.all():
                if available and not np.allclose(orient, alt, atol=5e-5):
                    raise ValueError("Conflicting support orientations")
                orient = alt
                available = True
        obs.append(np.r_[err, orient])
        am.append(available)
    out = pack(
        theta,
        mask,
        geo,
        sub(np.arange(len(s))),
        sub(np.arange(len(s), len(rows))),
        np.array(obs),
        am,
    )
    canonical = [
        dict(row, total_position_error_mm=ob[:3].tolist()) for row, ob in zip(s, obs)
    ]
    extra, _ = support_variance(canonical, out["observed"])
    explicit = []
    for row in s:
        sigma, vis = optional(row.get("measurement_precision_mm", missing), 1)
        if vis[0] and sigma[0] < 0:
            raise ValueError("Negative position measurement precision")
        explicit.append(float(sigma[0]) ** 2)
    out["support_extra_variance_mm2"] = extra + extra.new_tensor(explicit)
    return out


def released():
    r = data.read(data.T / "release.json")
    p = data.R / r["checkpoint"]
    if data.sha(p) != r["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed")
    for name, digest in r["code"].items():
        if data.sha(data.T / name) != digest:
            raise ValueError("Model code changed: " + name)
    for name, digest in r["deployed_code"].items():
        if data.sha(data.R / name) != digest:
            raise ValueError("V8 deployed predictor changed: " + name)
    return load_model(p)


def run_model(net, public):
    with torch.no_grad():
        packed = adapt(public)
        from V8.geometry_addback.candidate import forward
        o = forward(net, packed)
        z = o["theta"]
        r = packed["reach"]
        rating = packed["rating"]
        values = torch.cat(
            (z[:3], torch.rad2deg(z[3:9] / r), z[9:] / scale_flex(r, rating))
        )
        keys = (
            "installation_translation_mm",
            "joint_offset_deg",
            "joint_compliance_rad_per_nm",
        )
        completed = {}
        start = 0
        for name, width in zip(keys, (3, 6, 6)):
            ix = slice(start, start + width)
            provided = packed["mask"][ix].bool()
            val = torch.where(provided, packed["theta"][ix], values[ix]).tolist()
            completed[name] = {
                "value": val,
                "completed_value": val,
                "observed_mask": provided.tolist(),
                "status": ["observed" if v else "imputed" for v in provided.tolist()],
            }
            start += width
        qm = o["mass_fraction"] * rating
        qm = torch.where(packed["query"]["kg_mask"].bool(), packed["query"]["kg"], qm)
        query = [
            {
                "load_group": row.get("load_group")
                if row.get("load_group_observed", True)
                and row.get("load_group") != "unknown_all"
                else None,
                "mass_kg": {
                    "completed_value": float(qm[i]),
                    "observed_mask": bool(packed["query"]["kg_mask"][i]),
                    "status": "observed"
                    if packed["query"]["kg_mask"][i]
                    else "imputed",
                },
                "com_flange_mm": {
                    "completed_value": o["com_mm"][i].tolist(),
                    "observed_mask": packed["query"]["com_mask"][i].bool().tolist(),
                    "status": [
                        "observed" if x else "imputed"
                        for x in packed["query"]["com_mask"][i].tolist()
                    ],
                },
            }
            for i, row in enumerate(public["query"])
        ]
        o["completion"] = {
            "scene": completed,
            "queries": query,
            "query_mass_kg": qm.tolist(),
            "meaning": "Support-posterior point estimates with bounded-field position refinement when available; confirmed input values retain observed status.",
        }
        return o


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    net = released()
    data_in = json.loads(a.input.read_text())
    o = run_model(net, data_in.get("inputs", data_in))
    result = {
        "frame": "world",
        "source_order": [
            "installation_translation",
            "effective_joint_bias",
            "payload",
            "unknown",
        ],
        "units": ["mm", "rotvec_degree"],
        "total": o["total"].tolist(),
        "parts": o["parts"].tolist(),
        "completion": o["completion"],
    }
    with a.output.open("x") as fp:
        json.dump(result, fp, allow_nan=False)


if __name__ == "__main__":
    main()
