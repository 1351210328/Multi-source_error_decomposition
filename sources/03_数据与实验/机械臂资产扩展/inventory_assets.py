"""Read-only static inventory of local Isaac public industrial-arm assets.

Run with Isaac's bundled Python. USD libraries are loaded without SimulationApp;
no stage is saved and no PhysX/native validation is implied by this inventory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from collections import Counter

BRANDS = ("Fanuc", "UniversalRobots", "Kuka", "Kawasaki", "Denso", "Techman",
          "Yaskawa", "comau", "Ufactory", "Mecademic", "Kinova", "Flexiv",
          "FrankaRobotics", "RethinkRobotics", "RobotStudio")
EXCLUDE_PARTS = {".thumbs", "payloads", "configurations", "configuration", "Legacy",
                 "DetailedProps", "Props", "meshes", "Materials", "grippers"}


def bootstrap(isaac_root):
    global Usd, UsdGeom, UsdPhysics
    lib = next((isaac_root / "extscache").glob("omni.usd.libs-*"))
    sys.path.insert(0, str(lib))
    handles = [os.add_dll_directory(str(lib / "bin")),
               os.add_dll_directory(str(isaac_root / "kit"))]
    from pxr import Usd, UsdGeom, UsdPhysics
    return handles


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def value(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None  # Unbounded authored limits are explicitly unknown/unbounded.
    if v is None or isinstance(v, (str, bool, int, float)):
        return v
    if hasattr(v, "GetReal"):
        return [float(v.GetReal()), *map(float, v.GetImaginary())]
    return [value(x) for x in v]


def matrix(m):
    # USD row-vector matrices are transposed to the column-vector convention.
    return [[float(m[j][i]) for j in range(4)] for i in range(4)]


def body_target(joint, side):
    targets = getattr(joint, f"GetBody{side}Rel")().GetTargets()
    return str(targets[0]) if targets else None


def joint_record(prim):
    joint = UsdPhysics.Joint(prim)
    if prim.IsA(UsdPhysics.RevoluteJoint):
        typed = UsdPhysics.RevoluteJoint(prim)
    elif prim.IsA(UsdPhysics.PrismaticJoint):
        typed = UsdPhysics.PrismaticJoint(prim)
    else:
        typed = None
    return {"name": prim.GetName(), "path": str(prim.GetPath()),
            "type": prim.GetTypeName(), "body0": body_target(joint, 0),
            "body1": body_target(joint, 1), "enabled": joint.GetJointEnabledAttr().Get(),
            "axis": typed.GetAxisAttr().Get() if typed else None,
            "lower_limit": value(typed.GetLowerLimitAttr().Get()) if typed else None,
            "upper_limit": value(typed.GetUpperLimitAttr().Get()) if typed else None,
            "local_pos0": value(joint.GetLocalPos0Attr().Get()),
            "local_rot0_wxyz": value(joint.GetLocalRot0Attr().Get()),
            "local_pos1": value(joint.GetLocalPos1Attr().Get()),
            "local_rot1_wxyz": value(joint.GetLocalRot1Attr().Get())}


def ordered_arm(brand, records):
    by_name = {r["name"]: r for r in records}
    if brand == "UniversalRobots":
        names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                 "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
    elif brand == "Fanuc":
        names = [f"J{i}" for i in range(1, 7)]
    elif brand in ("Denso", "comau"):
        names = [f"joint_{i}" for i in range(1, 7)]
    elif brand in ("Kawasaki", "Ufactory"):
        if brand == "Ufactory" and "joint7" in by_name:
            return []  # A genuine seventh positioning axis cannot be treated as an accessory.
        names = [f"joint{i}" for i in range(1, 7)]
    elif brand == "Kuka" and "joint_a1" in by_name:
        names = [f"joint_a{i}" for i in range(1, 7)]
    elif brand == "Techman":
        names = ["shoulder_1_joint", "shoulder_2_joint", "elbow_joint",
                 "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
    elif brand == "Yaskawa":
        names = [f"joint_{i}_{s}" for i, s in enumerate(("s", "l", "u", "r", "b", "t"), 1)]
    else:
        moving = [r for r in records if r["type"] in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint")]
        if len(moving) != 6:
            return []
        roots = [r for r in moving if not any(x["body1"] == r["body0"] for x in moving)]
        chain = []
        while len(roots) == 1:
            current = roots[0]
            chain.append(current)
            roots = [r for r in moving if r["body0"] == current["body1"] and r not in chain]
        return chain if len(chain) == 6 else []
    return [by_name[n] for n in names] if all(n in by_name for n in names) else []


def connected_serial(chain, records):
    fixed = [r for r in records if r["type"] == "PhysicsFixedJoint" and r["enabled"] is not False]
    def connected(a, b):
        frontier, seen = [a], set()
        while frontier:
            node = frontier.pop()
            if node == b:
                return True
            if node in seen:
                continue
            seen.add(node)
            frontier.extend(r["body1"] for r in fixed if r["body0"] == node)
        return False
    return len(chain) == 6 and all(r["type"] == "PhysicsRevoluteJoint" and r["enabled"] is not False for r in chain) and all(connected(a["body1"], b["body0"]) for a, b in zip(chain, chain[1:]))


def inspect(path, asset_root):
    rel = path.relative_to(asset_root).as_posix()
    brand = rel.split("/")[0]
    result = {"asset_relative_path": rel, "brand": brand,
              "asset_sha256": sha256(path), "asset_bytes": path.stat().st_size,
              "validation_level": "static_usd_only"}
    try:
        stage = Usd.Stage.Open(str(path))
        if stage is None:
            raise ValueError("USD stage failed to open")
        default = stage.GetDefaultPrim()
        prims = list(stage.Traverse())
        joints = [joint_record(p) for p in prims if p.IsA(UsdPhysics.Joint)]
        arm = ordered_arm(brand, joints)
        serial = connected_serial(arm, joints)
        world = [r for r in joints if r["type"] == "PhysicsFixedJoint" and not r["body0"] and r["body1"]]
        result.update(default_prim=str(default.GetPath()) if default else None,
                      articulation_roots=[str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)],
                      world_fixed_joints=world,
                      arm_joint_names=[r["name"] for r in arm], arm_chain=arm,
                      is_six_revolute_serial_chain=serial, all_joints=joints,
                      joint_type_counts=dict(Counter(r["type"] for r in joints)),
                      moving_joint_count=sum(r["type"] in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint") for r in joints),
                      meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
                      up_axis=str(UsdGeom.GetStageUpAxis(stage)))
        arm_names = set(result["arm_joint_names"])
        result["extra_moving_joints"] = [r for r in joints if r["type"] in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint") and r["name"] not in arm_names]
        result["base_body_path"] = world[0]["body1"] if len(world) == 1 else None
        result["last_arm_body_path"] = arm[-1]["body1"] if arm else None
        cache = UsdGeom.XformCache()
        tcp = []
        if arm:
            last_prim = stage.GetPrimAtPath(arm[-1]["body1"])
            last_world = cache.GetLocalToWorldTransform(last_prim)
            for p in prims:
                name = p.GetName().lower()
                if (name in ("flange", "tool0", "tcp", "fanuc_flange") and
                        p.IsA(UsdGeom.Xformable) and not p.IsA(UsdPhysics.Joint)):
                    # Candidate may be outside terminal body; ancestry recorded explicitly.
                    terminal_descendant = str(p.GetPath()).startswith(str(last_prim.GetPath()) + "/")
                    tcp.append({"kind": "authored_prim", "path": str(p.GetPath()),
                                "terminal_body_descendant": terminal_descendant,
                                "last_body_to_tcp_matrix_m": matrix(cache.GetLocalToWorldTransform(p) * last_world.GetInverse())})
            for r in joints:
                if r["type"] == "PhysicsFixedJoint" and r["body0"] == arm[-1]["body1"] and r["body1"]:
                    tcp.append({"kind": "parent_joint_frame", "path": r["path"],
                                "terminal_body_descendant": True,
                                "local_position_m": r["local_pos0"],
                                "local_rotation_wxyz": r["local_rot0_wxyz"]})
        result["tcp_candidates"] = tcp
        result["tcp_status"] = "authored_reference_available" if tcp else "requires_explicit_tcp_definition"
        result["link_mass_attributes"] = [{"path": str(p.GetPath()),
            "mass_kg": value(UsdPhysics.MassAPI(p).GetMassAttr().Get()),
            "density_kg_m3": value(UsdPhysics.MassAPI(p).GetDensityAttr().Get())}
            for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        layer_paths = [Path(layer.realPath) for layer in stage.GetUsedLayers() if layer.realPath]
        result["used_layer_count"] = len(layer_paths)
        result["used_layer_paths"] = [p.as_posix() for p in layer_paths]
        signature = [{k: r[k] for k in ("type", "axis", "lower_limit", "upper_limit", "local_pos0", "local_pos1", "local_rot0_wxyz", "local_rot1_wxyz")} for r in arm]
        result["arm_joint_definition_sha256"] = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest() if arm else None
        if brand in ("Mecademic", "RobotStudio") or (brand == "UniversalRobots" and path.stem in ("ur3", "ur3e")) or (brand == "Ufactory" and path.stem == "lite6"):
            decision = "excluded_micro_or_educational"
            reason = "Scope selection: miniature/desktop or educational platform; not used in the main industrial cohort."
        elif brand == "Kinova":
            decision = "excluded_specialized_application"
            reason = "Scope selection: assistive/research-oriented arm, omitted from the main industrial positioning cohort."
        elif not serial:
            decision = "excluded_non_six_revolute_chain"
            reason = "No verified native six-revolute serial positioning chain; no freezing a seventh arm axis to force compatibility."
        else:
            decision = "candidate_industrial_6r"
            reason = "Six-revolute industrial arm chain statically verified; native limits/TCP/gravity/collision validation remains required."
        result.update(decision=decision, reason=reason)
    except Exception as exc:
        result.update(decision="requires_asset_review", reason=type(exc).__name__ + ": " + str(exc))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=Path(r"E:\IsaacSim\Assets\Isaac\6.0\Isaac\Robots"))
    parser.add_argument("--isaac-root", type=Path, default=Path(r"E:\IsaacSim\IsaacSim"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("asset_inventory.json"))
    args = parser.parse_args()
    handles = bootstrap(args.isaac_root)
    paths = sorted(p for brand in BRANDS for p in (args.asset_root / brand).rglob("*")
                   if p.is_file() and p.suffix in (".usd", ".usda") and
                   not (set(p.relative_to(args.asset_root / brand).parts[:-1]) & EXCLUDE_PARTS))
    records = []
    for index, path in enumerate(paths, 1):
        record = inspect(path, args.asset_root)
        records.append(record)
        print(f"{index}/{len(paths)} {record['asset_relative_path']} {record['decision']}", flush=True)
    duplicate_groups = {}
    for r in records:
        key = r.get("arm_joint_definition_sha256")
        if key:
            duplicate_groups.setdefault(key, []).append(r["asset_relative_path"])
    report = {"schema_version": "industrial_asset_inventory_v1", "inventory_date": "2026-11-17",
              "asset_root": str(args.asset_root), "usd_version": list(Usd.GetVersion()),
              "selection_scope": "Top-level robot asset entries of industrial-arm and explicit comparison brands; thumbnails, configuration layers, meshes, legacy/tool variants excluded.",
              "brands_scanned": list(BRANDS),
              "all_asset_root_brands": sorted(p.name for p in args.asset_root.iterdir() if p.is_dir()),
              "validation_level": "static_usd_only; no native PhysX validation or manufacturer rating certification implied",
              "summary": {"assets_inspected": len(records), "decision_counts": dict(Counter(r["decision"] for r in records)),
                          "brand_counts": dict(Counter(r["brand"] for r in records))},
              "potential_joint_definition_duplicate_groups": [v for v in duplicate_groups.values() if len(v) > 1],
              "duplicate_note": "Identical joint definitions flag possible variants; geometry/inertia/assets must be compared before counting independent model families.",
              "assets": records, "script_sha256": sha256(Path(__file__))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
