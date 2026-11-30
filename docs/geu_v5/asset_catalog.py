"""Recompute v5 structure and kinematic groups from an OpenUSD audit snapshot."""
from __future__ import annotations

import collections
import csv
import gzip
from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from geu_v5.physics import chain_frames, pose


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def frame(record, unit):
    t, quat = record
    return pose(np.array(t) * unit, Rotation.from_quat(quat, scalar_first=True).as_matrix())


def compile_chain(model):
    record = model["usd"]
    unit = record["meters_per_unit"]
    fixed = collections.defaultdict(list)
    mount_points = {}
    for joint in record["fixed"]:
        a, b = joint["body0"], joint["body1"]
        f0, f1 = (frame(joint[key], unit) for key in ("frame0", "frame1"))
        ab = f0 @ np.linalg.inv(f1)
        fixed[a].append((b, ab))
        fixed[b].append((a, np.linalg.inv(ab)))
        mount_points[joint["name"]] = f0

    def rigid_transform(start, end):
        pending = collections.deque([(start, np.eye(4))])
        seen = {start}
        while pending:
            current, t = pending.popleft()
            if current == end:
                return t
            for neighbor, relative in fixed[current]:
                if neighbor not in seen:
                    pending.append((neighbor, t @ relative))
                    seen.add(neighbor)
        raise ValueError(f"Missing fixed path {start!r} to {end!r}")

    before, after, axes = [], [], []
    previous = record["base"]
    for joint in record["axes"]:
        before.append(rigid_transform(previous, joint["body0"]) @ frame(joint["frame0"], unit))
        after.append(np.linalg.inv(frame(joint["frame1"], unit)))
        axes.append(np.eye(3)["XYZ".index(joint["axis"])])
        previous = joint["body1"]
    tip = record["tip"]
    refs = record["flange_refs"]
    registered = record["registered"]
    if registered:
        chosen = registered["asset_definition"].removeprefix("parent_joint_frame:")
    else:
        chosen = tip + "/flange" if tip + "/flange" in refs else tip
        if model["brand"] == "Kinova":
            chosen = next(x for x in mount_points if x.endswith("_joint_end_effector"))
    if chosen in refs:
        flange = np.array(refs[chosen])
        flange[:3, 3] *= unit
    elif chosen in mount_points:
        flange = mount_points[chosen]
    elif chosen == tip:
        flange = np.eye(4)
    else:
        raise ValueError(f"Unresolved flange {model['path']}")
    bodies, directions, origins = chain_frames(np.zeros(6), before, axes, after)
    return dict(before=np.array(before), after=np.array(after), axes=np.array(axes),
                flange=flange, zero_flange=bodies[-1] @ flange, flange_source=chosen,
                provisional_flange=chosen == tip, directions=directions, origins=origins,
                axis_points=origins - np.sum(directions * origins, axis=-1, keepdims=True) * directions)


def rotation_delta(a, b):
    return Rotation.from_matrix(np.swapaxes(a, -1, -2) @ b).magnitude()


def same(a, b, include_flange):
    d = a["directions"] - b["directions"]
    if np.max(np.linalg.norm(d, axis=1)) > 1e-5:
        return False
    if np.max(np.linalg.norm(a["axis_points"] - b["axis_points"], axis=1)) > 1e-5:
        return False
    if not include_flange:
        return True
    x, y = a["zero_flange"], b["zero_flange"]
    return bool(np.linalg.norm(x[:3, 3] - y[:3, 3]) <= 1e-5 and rotation_delta(x[:3, :3], y[:3, :3]) <= 1e-5)


def analyze(snapshot):
    models = snapshot["models"]
    pure = [m for m in models if not m["audit"]["closed"]]
    assert len(models) == 109 and len(pure) == 96
    assert len({m["signature"] for m in models}) == 81
    assert len({m["signature"] for m in pure}) == 72
    compiled = {m["path"]: compile_chain(m) for m in models}
    result = {}
    for with_flange in (False, True):
        groups = []
        for m in sorted(pure, key=lambda r: r["path"]):
            s = compiled[m["path"]]
            matches = [g for g in groups if any(same(s, compiled[x["path"]], with_flange) for x in g)]
            if not matches:
                groups.append([m])
                continue
            if len(matches)!=1 or any(not same(s, compiled[x["path"]], with_flange) for x in matches[0]):
                raise ValueError("Non-transitive kinematic tolerance cluster")
            matches[0].append(m)
        result[with_flange] = groups
    return result, compiled


def choose(m, geometry):
    audit = m["audit"]
    return (not (audit["collision"] or audit["v8_hash_match"]),
            geometry["provisional_flange"],
            bool(audit["missing_mass"] or audit["missing_com"]),
            not audit["v8_hash_match"], m["status"] != "V8 专项", m["path"])


def differences(m, ref, s, sr):
    frame_compare = {}
    raw = m["usd"]["axes"]
    other = ref["usd"]["axes"]
    for side in ("frame0", "frame1"):
        f = np.stack([frame(j[side], m["audit"]["units"]) for j in raw])
        r = np.stack([frame(j[side], ref["audit"]["units"]) for j in other])
        frame_compare[side + "_mm"] = (1000*np.linalg.norm(f[:, :3, 3] - r[:, :3, 3], axis=1)).tolist()
        frame_compare[side + "_rad"] = rotation_delta(f[:, :3, :3], r[:, :3, :3]).tolist()
    x, y = s["zero_flange"], sr["zero_flange"]
    return dict(
        equivalent=same(s,sr,True),
        base_origin_deltas_mm=(1000*np.linalg.norm(s["origins"]-sr["origins"],axis=1)).tolist(),
        axis_direction_deltas_rad=np.arctan2(np.linalg.norm(np.cross(s["directions"], sr["directions"]),axis=1),
                                            np.sum(s["directions"] * sr["directions"],axis=1)).tolist(),
        **frame_compare,
        base_to_flange_delta_mm=float(1000*np.linalg.norm(x[:3, 3] - y[:3, 3])),
        base_to_flange_delta_rad=float(rotation_delta(x[:3, :3], y[:3, :3])),
        limits_equal=m["audit"]["limits"]==ref["audit"]["limits"],
        ref_limits_deg=ref["audit"]["limits"],
    )


def build(snapshot, output):
    groups, compiled = analyze(snapshot)
    assert len(groups[True]) == 79
    topology = {}
    for true_group in groups[False]:
        key = digest(sorted(m["path"] for m in true_group))
        topology.update((m["path"], key) for m in true_group)
    old = collections.defaultdict(list)
    for m in snapshot["models"]:
        if not m["audit"]["closed"]:
            old[m["signature"]].append(m)
    by_path = {}
    model_groups = []
    fk_max = [0.,0.]
    rng = np.random.default_rng(1297)
    angles = rng.uniform(-np.pi, np.pi, (32, 6))
    for group in groups[True]:
        rep = min(group, key=lambda m: choose(m,compiled[m["path"]]))
        reference = compiled[rep["path"]]
        structure = topology[rep["path"]]
        signed_geometry = {k: np.round(reference[k], 10).tolist() for k in ("directions","axis_points","zero_flange")}
        key = digest(signed_geometry)
        model_groups.append(dict(signature=key, structure=structure, brand=rep["brand"], model=rep["label"], path=rep["path"],
                                 aliases=[m["path"] for m in group if m!=rep], all_members=[m["path"] for m in group]))
        for m in group:
            cs = compiled[m["path"]]
            assert topology[m["path"]]==structure
            a = chain_frames(angles, cs["before"], cs["axes"], cs["after"])[0][:,-1] @ cs["flange"]
            b = chain_frames(angles, reference["before"], reference["axes"], reference["after"])[0][:,-1] @ reference["flange"]
            fk_max[0]=max(fk_max[0],float(1000*np.max(np.linalg.norm(a[:,:3,3]-b[:,:3,3],axis=1))))
            fk_max[1]=max(fk_max[1],float(np.max(rotation_delta(a[:,:3,:3],b[:,:3,:3]))))
            by_path[m["path"]]=(rep,key,structure)

    # Assign structure clusters, avoiding an OOD split caused solely by flange or lifetime settings.
    namespace="geu-v5-geometric-cluster-20261129"
    buckets=collections.defaultdict(list)
    for m in model_groups:
        buckets[m["structure"]].append(m)
    assigned={0:()}
    for structure, members in sorted(buckets.items(), key=lambda x:digest([namespace,x[0]])):
        for total, order in list(assigned.items()):
            assigned.setdefault(total+len(members),order+(structure,))
    ood=set(assigned[16])
    recipe=dict(configurations=400, loads=6, repeats=3, support=[8,12,16,24,32,48,64,96,128,192,256,384,512])
    roles=collections.Counter()
    for m in model_groups:
        key=m["signature"]
        order=sorted(range(200),key=lambda i:digest([namespace,"install_role",key,i]))
        if m["structure"] in ood:
            assignments={"Test-OOD":list(range(200))}
        else:
            assignments={r:sorted(order[i:j]) for r,i,j in (("Train",0,140),("Validation-Selection",140,160),
                                                           ("Validation-Calibration",160,180),("Test-ID",180,200))}
        assert len(set(itertools.chain.from_iterable(assignments.values())))==200
        m["installations_by_role"]=assignments
        m["partition"]="OOD" if m["structure"] in ood else "ID"
        for role,ids in assignments.items():
            roles[role]+=len(ids)
    assert sum(roles.values())==15800 and roles["Train"]==8820 and roles["Test-OOD"]==3200
    streams=["G","E","U","q","load","robot","sensor","episode"]
    child_seeds={
        digest([namespace,"rng",m["signature"],i,stream])[:32]
        for m in model_groups for i in range(200) for stream in streams
    }
    assert len(child_seeds)==sum(roles.values())*len(streams)
    model_groups.sort(key=lambda m:(m["partition"],m["brand"],m["model"]))
    split_by_path={m["path"]:m for m in model_groups}
    audit_rows=[]
    for m in snapshot["models"]:
        s=compiled[m["path"]]
        ref,key,structure=by_path.get(m["path"],(None,None,None))
        old_ref=old[m["signature"]][0] if old.get(m["signature"]) and ref else None
        split=split_by_path.get(ref["path"]) if ref else None
        a=m["audit"]
        record={
            "brand":m["brand"],"model":m["label"],"usd_path":m["path"],"source_sha256":a["sha"],
            "usd_layers_sha256":digest(dict(a["layers"])),
            "original_excel_signature":m["signature"],"geometry_structure":structure,
            "nominal_fk_signature":key,"flange_config":digest(np.round(s["zero_flange"],10).tolist()),
            "physical_config":digest(m["body_properties"]) if m["body_properties"] else None,
            "limit_config":digest(a["limits"]),
            "v4_limit_inclusive_signature":digest([key,a["limits"]]) if key else None,
            "disposition":"representative" if ref==m else "alias" if ref else "excluded_passive_loop",
            "representative":ref["label"] if ref else None,
            "kinematics_partition":split["partition"] if split else None,
            "joints":[r["name"] for r in m["usd"]["axes"]],
            "axis_directions_at_zero":s["directions"].tolist(),
            "axis_origins_m":s["origins"].tolist(),
            "base_to_flange_at_zero_m":s["zero_flange"].tolist(),
            "flange_reference":s["flange_source"],
            "terminal_reference_check_needed":s["provisional_flange"],
            "limits_deg":a["limits"],"up_axis":a["zup"],"meters_per_unit":a["units"],
            "compare_to_representative":differences(m,ref,s,compiled[ref["path"]]) if ref else None,
            "old_signature_reference":old_ref["label"] if old_ref else None,
            "compare_to_old_signature_reference":differences(m,old_ref,s,compiled[old_ref["path"]]) if old_ref else None,
            "rated_payload_reference_kg":m.get("historical_reference_payload_kg"),
            "v8_native_hint":m["status"],"authored_collision_prims":a["collision"],
            "mass_or_com_audit_needed":bool(a["missing_mass"] or a["missing_com"]),
            "production_admission":"excluded" if ref is None else "pending_physical_qualification",
        }
        audit_rows.append(record)
    dispositions=collections.Counter(r["disposition"] for r in audit_rows)
    assert dispositions=={"representative":79,"alias":17,"excluded_passive_loop":13}
    v4={r["v4_limit_inclusive_signature"] for r in audit_rows if r["v4_limit_inclusive_signature"]}
    assert len(v4)==80
    count=recipe["configurations"]*recipe["loads"]*recipe["repeats"]
    status=dict(source_models=109,total_original_signatures=81,serial_models=96,serial_original_signatures=72,
                structure_clusters=len(groups[False]),v4_limit_inclusive_groups=len(v4),nominal_fk_groups=79,
                aliases=17,passive_excluded=13,unique_child_seeds=len(child_seeds),
                fk_probe_max_mm=fk_max[0],fk_probe_max_rad=fk_max[1],model_partitions=dict(collections.Counter(m["partition"] for m in model_groups)),
                installations_by_role=dict(roles),observations_by_role={r:n*count for r,n in roles.items()})
    manifest=dict(status="production_blocked_pending_evidence_and_explicit_approval",revision="geu-v5-20261129",
                  seed_namespace=namespace,seed_definition="SHA-256 of canonical JSON array [namespace, 'rng', signature, slot, stream], first 128 bits",
                  streams=streams,recipe=recipe,summary=status,
                  models=model_groups)
    (output/"split_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    with (output/"asset_mapping.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(audit_rows[0]))
        writer.writeheader()
        for row in audit_rows:
            writer.writerow({k: json.dumps(v,ensure_ascii=False,separators=(",",":")) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    return status, compiled, model_groups, audit_rows


def read_snapshot(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return json.load(f)


if __name__=="__main__":
    report,*_=build(read_snapshot(Path(sys.argv[1])),Path(sys.argv[2]))
    print(json.dumps(report,indent=2,ensure_ascii=False))

