"""Export masked scene/support/query tasks from complete v4 truth; stdlib only.

This adapter does not run Isaac Sim or change any source file. Only ``inputs``
may be sent to a predictor; ``targets`` and ``metadata`` are separate records.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

VERSION = "scene_tasks_v1"
PROFILES = ("full", "scene_hidden", "load_hidden", "position_only", "mixed",
            "orientation_hidden")
SOURCES = ("installation", "joint", "payload", "unknown")
SCENE_FIELDS = ("installation_translation_mm", "installation_rotation_wxyz",
                "joint_offset_deg", "joint_compliance_rad_per_nm")
ROBOT_FIELDS = ("robot_model", "arm_joint_names", "joint_limits_deg",
                "joint_frames", "root_body_to_base_matrix_m",
                "last_body_to_tcp_matrix_m", "tcp_definition",
                "reach_reference_mm", "rated_payload_kg")
SPLITS = ("train", "development", "calibration", "test")


def dumps(value, **kwargs):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, **kwargs)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(dumps(parts).encode()).digest()[:8], "big")


def vector(row, prefix, suffix="", axes="xyz"):
    return [float(row[f"{prefix}_{axis}{suffix}"]) for axis in axes]


def quaternion_from_xyz_degrees(euler):
    """Rz(rz) Ry(ry) Rx(rx); the delta rotates about the mounting origin."""
    x, y, z = (math.radians(v) / 2 for v in euler)
    cx, cy, cz = math.cos(x), math.cos(y), math.cos(z)
    sx, sy, sz = math.sin(x), math.sin(y), math.sin(z)
    q = [cx * cy * cz + sx * sy * sz, sx * cy * cz - cx * sy * sz,
         cx * sy * cz + sx * cy * sz, cx * cy * sz - sx * sy * cz]
    return [-v for v in q] if q[0] < 0 else q


def masked(value, visible=True, element_mask=None):
    if element_mask is not None:
        return {"value": [v if m else None for v, m in zip(value, element_mask)],
                "observed_mask": element_mask}
    return {"value": copy.deepcopy(value) if visible else None,
            "observed_mask": int(visible)}


def completion(value, input_field):
    mask = input_field["observed_mask"]
    return {"value": copy.deepcopy(value),
            "truth_mask": [1 for _ in mask] if isinstance(mask, list) else 1,
            "loss_mask": [1 - m for m in mask] if isinstance(mask, list) else 1 - mask}


def truth_scene(scene):
    return {
        "installation_translation_mm": scene["installation_translation_scene_mm"],
        "installation_rotation_wxyz": quaternion_from_xyz_degrees(
            scene["installation_euler_scene_deg"]),
        "joint_offset_deg": scene["joint_offset_deg"],
        "joint_compliance_rad_per_nm": scene["joint_compliance_rad_per_nm"],
    }


def make_nominal(scene, model):
    return {
        "robot_nominal": {key: copy.deepcopy(model[key]) for key in ROBOT_FIELDS},
        "coordinate_system": {
            "output_frame": "scene", "units": {"position": "mm", "angle": "deg",
                "structure_matrix_translation": "m", "compliance": "rad/(N*m)"},
            "scene_frame": copy.deepcopy(scene["scene_frame"]),
            "nominal_base_position_mm": scene["nominal_base_position_scene_mm"],
            "nominal_base_orientation_wxyz": scene["nominal_base_quaternion_wxyz"],
            "installation_rule": "t_actual=t_nominal+delta_t_scene; "
                "R_actual=R_delta_scene@R_nominal; rotation about mounting origin",
        },
        "fixed_auxiliary_joint_positions_rad": copy.deepcopy(
            scene.get("auxiliary_joint_positions_rad", {})),
    }


def row_input(row, token, support):
    item = {
        "command_joint_deg": vector(row, "joint_angle_ideal", "_deg", "123456"),
        "target_pose": {
            "position_mm": vector(row, "tcp_position_ideal", "_mm"),
            "orientation_wxyz": vector(row, "tcp_quaternion_ideal", axes="wxyz")},
        "load_group": token,
    }
    if support:
        item.update({
            "total_position_error_mm": vector(row, "position_error_total", "_mm"),
            "actual_orientation_wxyz": masked(vector(row, "tcp_quaternion_actual", axes="wxyz")),
            # q_actual is simulated equilibrium, not an encoder observation.
            "joint_feedback_deg": masked(None, False),
            "measurement_method": masked("synthetic_gaussian_observation"),
            "measurement_precision_mm": masked(None, False),
            "data_quality": masked(None, False),
            "repeat_index": masked(int(row["repeat_id"])),
            "batch_token": masked(None, False),
        })
    return item


def row_target(row):
    parts = {}
    for source in SOURCES:
        pos = vector(row, "unknown_mean", "_mm") if source == "unknown" else vector(
            row, f"position_error_{source}", "_mm")
        parts[source] = {"position_mean_mm": pos, "orientation_rotvec_deg": vector(
            row, f"orientation_error_{source}", "_deg")}
    return {
        "total_position_mean_mm": [sum(parts[k]["position_mean_mm"][i]
                                        for k in SOURCES) for i in range(3)],
        "total_position_observed_mm": vector(row, "position_error_total", "_mm"),
        "total_orientation_rotvec_deg": vector(row, "orientation_error_total", "_deg"),
        "contributions": parts,
        "unknown_covariance_mm2": {key: float(row[f"unknown_cov_{key}_mm2"])
                                  for key in ("xx", "yy", "zz", "xy", "xz", "yz")},
        "label_mask": {"total_position_mean": 1, "total_position_observed": 1,
                       "total_orientation": 1, "contributions": 1, "unknown_covariance": 1},
    }


def close(a, b, tolerance=1e-6):
    return all(abs(x - y) <= tolerance for x, y in zip(a, b))


def check_vector(value, size, name, quaternion=False):
    if not isinstance(value, list) or len(value) != size or not all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in value):
        raise ValueError("Invalid vector: " + name)
    if quaternion and abs(sum(v*v for v in value)-1) > 1e-8:
        raise ValueError("Invalid unit quaternion: " + name)


def check_source_row(row):
    observed = vector(row, "position_error_total", "_mm")
    actual = vector(row, "tcp_position_actual", "_mm")
    nominal = vector(row, "tcp_position_ideal", "_mm")
    summed = [sum(float(row[f"position_error_{k}_{axis}_mm"]) for k in SOURCES)
              for axis in "xyz"]
    orientation = [sum(float(row[f"orientation_error_{k}_{axis}_deg"]) for k in SOURCES)
                   for axis in "xyz"]
    if not close(observed, summed) or not close(observed, [a-b for a, b in zip(actual, nominal)]):
        raise ValueError(f"Source position closure failed: {row['sample_id']}")
    if not close(orientation, vector(row, "orientation_error_total", "_deg")):
        raise ValueError(f"Source orientation closure failed: {row['sample_id']}")
    for state in ("ideal", "actual"):
        check_vector(vector(row, "tcp_quaternion_"+state, axes="wxyz"), 4,
                     "source orientation", quaternion=True)
    for key, value in row.items():
        if key not in ("sample_id", "scene_id", "robot_model", "pose_id"):
            if not math.isfinite(float(value)):
                raise ValueError(f"Non-finite source value: {key}")


def read_scene(source, scene_path, models):
    scene = json.loads(scene_path.read_text(encoding="utf-8-sig"))
    csv_path = source / "data" / (scene["scene_id"] + ".csv")
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or digest(csv_path) != scene["data_sha256"]:
        raise ValueError(f"Missing rows or source fingerprint mismatch: {csv_path}")
    model = models[scene["robot_model"]]
    if len(model["arm_joint_names"]) != 6:
        raise ValueError("This interface expects six commanded arm joints")
    by_pose = {}
    load_truth = {}
    pose_commands = {}
    for index, row in enumerate(rows):
        check_source_row(row)
        if row["scene_id"] != scene["scene_id"] or row["robot_model"] != scene["robot_model"]:
            raise ValueError("Source scene/model association mismatch")
        for actual, expected in ((vector(row, "joint_offset", "_deg", "123456"), scene["joint_offset_deg"]),
                (vector(row, "installation_translation", "_mm"), scene["installation_translation_scene_mm"]),
                (vector(row, "installation_euler", "_deg", ("rx", "ry", "rz")), scene["installation_euler_scene_deg"])):
            if not close(actual, expected, 1e-9):
                raise ValueError("Fixed parameter CSV/scene JSON mismatch")
        command = vector(row, "joint_angle_ideal", "_deg", "123456")
        if row["pose_id"] in pose_commands and command != pose_commands[row["pose_id"]]:
            raise ValueError("Command differs within the same pose group")
        pose_commands[row["pose_id"]] = command
        by_pose.setdefault(row["pose_id"], {}).setdefault(float(row["payload_mass_kg"]), []).append(index)
        mass = float(row["payload_mass_kg"])
        condition = {"mass_kg": mass, "com_flange_mm": vector(row, "payload_com", "_mm")}
        if mass in load_truth and condition != load_truth[mass]:
            raise ValueError("One mass maps to multiple COMs; explicit source load-group IDs required")
        load_truth[mass] = condition
    if len(rows) != scene["rows"] or len(by_pose) != scene["unique_poses"]:
        raise ValueError("Source scene counts do not match its manifest")
    return scene, model, rows, by_pose, load_truth


def pose_groups(rows, by_pose, near_deg):
    """Connected components under periodic maximum joint-angle distance."""
    poses = sorted(by_pose)
    q = [vector(rows[next(iter(by_pose[p].values()))[0]], "joint_angle_ideal", "_deg", "123456")
         for p in poses]
    parent = list(range(len(poses)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(q):
        for j in range(i):
            if all(abs((x-y+180) % 360-180) <= near_deg for x, y in zip(a, q[j])):
                parent[find(i)] = find(j)
    groups = {}
    for i, pose in enumerate(poses):
        groups.setdefault(find(i), []).append(pose)
    return list(groups.values())


def sample_rows(groups, by_pose, count, rng):
    # Each selected cluster contributes one pose, one equally drawn mass, one repeat.
    result = []
    for group in groups[:count]:
        pose = rng.choice(group)
        mass = rng.choice(sorted(by_pose[pose]))
        result.append(rng.choice(by_pose[pose][mass]))
    return result


def sample_support(groups, by_pose, count, rng):
    """Choose one pose per cluster, then balance pose/mass conditions without replacement."""
    poses = [rng.choice(group) for group in groups]
    pools = {(pose, mass): rng.sample(indices, len(indices))
             for pose in poses for mass, indices in by_pose[pose].items()}
    used = {key: 0 for key in pools}
    selected = []
    if sum(map(len, pools.values())) < count:
        raise ValueError("Selected support poses contain too few distinct source records")
    # First cover every selected pose; then fill by least-used available condition.
    for pose in poses:
        key = rng.choice([key for key in pools if key[0] == pose])
        selected.append(pools[key].pop())
        used[key] += 1
    while len(selected) < count:
        candidates = [key for key in pools if pools[key]]
        minimum = min(used[key] for key in candidates)
        key = rng.choice([key for key in candidates if used[key] == minimum])
        selected.append(pools[key].pop())
        used[key] += 1
    rng.shuffle(selected)
    return selected


def hide(field, rng, missing_rate, elementwise=False):
    if field["observed_mask"] == 0:
        return
    if elementwise and isinstance(field["value"], list):
        field.update(masked(field["value"], element_mask=[int(rng.random() >= missing_rate)
                                                       for _ in field["value"]]))
    elif rng.random() < missing_rate:
        field.update(masked(None, False))


def apply_profile(inputs, profile, rng, missing_rate):
    if profile in ("scene_hidden", "position_only"):
        for key in SCENE_FIELDS:
            inputs["scene"][key] = masked(None, False)
    if profile in ("load_hidden", "position_only"):
        for load in inputs["load_groups"].values():
            for key in ("mass_kg", "com_flange_mm"):
                load[key] = masked(None, False)
    if profile in ("orientation_hidden", "position_only"):
        for support in inputs["support"]:
            support["actual_orientation_wxyz"] = masked(None, False)
    if profile == "mixed":
        # A scene-level draw plus field/component draws; masks are shared by scope.
        scene_drop = rng.random() < missing_rate
        for key in SCENE_FIELDS:
            field = inputs["scene"][key]
            if scene_drop:
                field.update(masked(None, False))
            else:
                hide(field, rng, missing_rate, elementwise=key != "installation_rotation_wxyz")
        for load in inputs["load_groups"].values():
            group_drop = rng.random() < missing_rate
            for field in load.values():
                if group_drop:
                    field.update(masked(None, False))
                else:
                    hide(field, rng, missing_rate, elementwise=isinstance(field["value"], list))
        type_drop = rng.random() < missing_rate
        for support in inputs["support"]:
            for key, field in support.items():
                if isinstance(field, dict) and "observed_mask" in field:
                    if key == "actual_orientation_wxyz" and type_drop:
                        field.update(masked(None, False))
                    else:
                        hide(field, rng, missing_rate)


def check_mask(field):
    value, mask = field["value"], field["observed_mask"]
    if isinstance(mask, list):
        if not isinstance(value, list) or len(mask) != len(value):
            raise ValueError("Component mask shape mismatch")
        for val, flag in zip(value, mask):
            check_mask({"value": val, "observed_mask": flag})
    elif mask not in (0, 1) or (mask == 0) != (value is None):
        raise ValueError("Missing marker and placeholder disagree")


def mask_counts(obj):
    observed = missing = 0
    if isinstance(obj, dict):
        if "observed_mask" in obj:
            mask = obj["observed_mask"]
            values = mask if isinstance(mask, list) else [mask]
            return sum(values), len(values)-sum(values)
        for value in obj.values():
            a, b = mask_counts(value)
            observed += a
            missing += b
    elif isinstance(obj, list):
        for value in obj:
            a, b = mask_counts(value)
            observed += a
            missing += b
    return observed, missing


def validate_task(task):
    inputs = task["inputs"]
    query_keys = {"command_joint_deg", "target_pose", "load_group"}
    support_keys = query_keys | {"total_position_error_mm", "actual_orientation_wxyz",
        "joint_feedback_deg", "measurement_method", "measurement_precision_mm",
        "data_quality", "repeat_index", "batch_token"}
    scene_keys = {"robot_nominal", "coordinate_system", "fixed_auxiliary_joint_positions_rad"} | set(SCENE_FIELDS)
    if set(inputs) != {"scene", "load_groups", "support", "query"} or set(inputs["scene"]) != scene_keys:
        raise ValueError("Input whitelist violation")
    for side, keys in (("support", support_keys), ("query", query_keys)):
        for item in inputs[side]:
            if set(item) != keys or item["load_group"] not in inputs["load_groups"]:
                raise ValueError("Record input whitelist or load association violation")
            check_vector(item["command_joint_deg"], 6, "command joints")
            check_vector(item["target_pose"]["position_mm"], 3, "target position")
            check_vector(item["target_pose"]["orientation_wxyz"], 4, "target orientation", quaternion=True)
            if side == "support":
                check_vector(item["total_position_error_mm"], 3, "support position observation")
                if item["actual_orientation_wxyz"]["observed_mask"]:
                    check_vector(item["actual_orientation_wxyz"]["value"], 4,
                                 "support orientation observation", quaternion=True)
            for field in item.values():
                if isinstance(field, dict) and "observed_mask" in field:
                    check_mask(field)
    if set(inputs["scene"]["robot_nominal"]) != set(ROBOT_FIELDS):
        raise ValueError("Nominal robot whitelist violation")
    for key in SCENE_FIELDS:
        check_mask(inputs["scene"][key])
    check_vector(inputs["scene"]["coordinate_system"]["nominal_base_orientation_wxyz"],
                 4, "nominal base orientation", quaternion=True)
    install_rotation = inputs["scene"]["installation_rotation_wxyz"]
    if install_rotation["observed_mask"]:
        check_vector(install_rotation["value"], 4, "installation rotation", quaternion=True)
    for load in inputs["load_groups"].values():
        for field in load.values():
            check_mask(field)
    for target in task["targets"]["query"]:
        parts = target["contributions"]
        for total_key, part_key in (("total_position_mean_mm", "position_mean_mm"),
                                    ("total_orientation_rotvec_deg", "orientation_rotvec_deg")):
            summed = [sum(parts[k][part_key][i] for k in SOURCES) for i in range(3)]
            if not close(target[total_key], summed):
                raise ValueError("Target closure failure")
    complete = task["targets"]["completion"]
    associations = [(inputs["scene"], complete["scene"])] + [
        (load, complete["load_groups"][token]) for token, load in inputs["load_groups"].items()]
    for source_fields, target_fields in associations:
        for key, target in target_fields.items():
            field = source_fields[key]
            mask, truth = field["observed_mask"], target["truth_mask"]
            expected = [int(t and not m) for t, m in zip(truth, mask)] if isinstance(mask, list) else int(truth and not mask)
            if expected != target["loss_mask"]:
                raise ValueError("Completion loss mask mismatch")
            if isinstance(mask, list):
                if any(m and v != t for m, v, t in zip(mask, field["value"], target["value"])):
                    raise ValueError("Provided component changed in completion target")
            elif mask and field["value"] != target["value"]:
                raise ValueError("Provided value changed in completion target")
    provenance = task["metadata"]["records"]
    if set(r["pose_id"] for r in provenance["support"]) & set(r["pose_id"] for r in provenance["query"]):
        raise ValueError("Support/query pose leakage")
    if set(task["metadata"]["sampling"]["support_cluster_ids"]) & set(task["metadata"]["sampling"]["query_cluster_ids"]):
        raise ValueError("Support/query near-neighbor leakage")


def make_task(scene_data, groups, split, seed, n_support, n_query, episode, profile, rate, support_poses=None):
    scene, model, rows, by_pose, load_truth = scene_data
    sample_seed = stable_seed(seed, scene["scene_id"], n_support, n_query, episode, support_poses)
    rng = random.Random(sample_seed)
    cluster_order = list(range(len(groups)))
    rng.shuffle(cluster_order)
    n_support_poses = support_poses if support_poses is not None else n_support
    if len(groups) < n_support_poses+n_query:
        raise ValueError("Insufficient disjoint pose clusters for support/query budgets")
    support_clusters = cluster_order[:n_support_poses]
    query_clusters = cluster_order[n_support_poses:n_support_poses+n_query]
    support_rows = sample_support([groups[i] for i in support_clusters], by_pose, n_support, rng)
    query_rows = sample_rows([groups[i] for i in query_clusters], by_pose, n_query, rng)
    masses = list({float(rows[i]["payload_mass_kg"]) for i in support_rows+query_rows})
    masses.sort()
    rng.shuffle(masses)
    token_for = {m: "g_"+format(rng.getrandbits(96), "024x") for m in masses}
    true_scene = truth_scene(scene)
    inputs = {"scene": make_nominal(scene, model), "load_groups": {}, "support": [], "query": []}
    inputs["scene"].update({key: masked(value) for key, value in true_scene.items()})
    for mass in masses:
        inputs["load_groups"][token_for[mass]] = {key: masked(value) for key, value in load_truth[mass].items()}
    for side, indices in (("support", support_rows), ("query", query_rows)):
        inputs[side] = [row_input(rows[i], token_for[float(rows[i]["payload_mass_kg"])], side == "support")
                        for i in indices]
    profile_seed = stable_seed(sample_seed, profile)
    apply_profile(inputs, profile, random.Random(profile_seed), rate)
    targets = {"query": [row_target(rows[i]) for i in query_rows], "completion": {
        "scene": {key: completion(value, inputs["scene"][key]) for key, value in true_scene.items()},
        "load_groups": {token_for[m]: {key: completion(value, inputs["load_groups"][token_for[m]][key])
                                      for key, value in load_truth[m].items()} for m in masses}}}
    metadata = {
        "task_id": f"{scene['scene_id']}_s{n_support}_e{episode}_{profile}",
        "scene_id": scene["scene_id"], "robot_model": scene["robot_model"],
        "split": split, "profile": profile, "sample_seed": sample_seed, "profile_seed": profile_seed,
        "records": {side: [{"source_row_0based": i, "sample_id": rows[i]["sample_id"],
                            "pose_id": rows[i]["pose_id"]} for i in indices]
                    for side, indices in (("support", support_rows), ("query", query_rows))},
        "sampling": {"support_records": n_support, "query_records": n_query,
            "support_unique_poses": len({rows[i]["pose_id"] for i in support_rows}),
            "query_unique_poses": len({rows[i]["pose_id"] for i in query_rows}),
            "support_cluster_ids": support_clusters, "query_cluster_ids": query_clusters,
            "method": "one pose per disjoint cluster; support pose/mass conditions balanced without replacement; query uniform mass then repeat"},
        "optional_input_counts": dict(zip(("observed", "missing"), mask_counts(inputs))),
    }
    task = {"schema_version": VERSION, "inputs": inputs, "targets": targets, "metadata": metadata}
    validate_task(task)
    return task


def split_scenes(names, seed):
    names = sorted(names)
    random.Random(stable_seed(seed, "scene_split")).shuffle(names)
    # Largest remainder allocation gives 7/1/1/1 for the current ten-scene demo.
    ratios = (0.7, 0.1, 0.1, 0.1)
    counts = [int(len(names)*r) for r in ratios]
    order = sorted(range(4), key=lambda i: (len(names)*ratios[i]-counts[i], -i), reverse=True)
    for i in order[:len(names)-sum(counts)]:
        counts[i] += 1
    assignments = {}
    start = 0
    for split, count in zip(SPLITS, counts):
        for name in names[start:start+count]:
            assignments[name] = split
        start += count
    return assignments


def schema_description():
    return {"schema_version": VERSION,
        "model_argument": "task['inputs'] ONLY; targets/metadata are private training or audit data",
        "layout": {"inputs": ["scene", "load_groups", "support", "query"],
                   "targets": ["query", "completion"], "metadata": "provenance, split, profile, seeds"},
        "nominal_robot_fields": list(ROBOT_FIELDS), "scene_completion_fields": list(SCENE_FIELDS),
        "load_completion_fields": ["mass_kg", "com_flange_mm"],
        "optional_field": {"value": "value or null (componentwise list allowed)",
                           "observed_mask": "0/1 or elementwise 0/1 list"},
        "completion_target": {"value": "truth", "truth_mask": "1 if truth available, componentwise if needed",
                              "loss_mask": "truth_mask*(1-observed_mask)"},
        "model_completion_output": ["completed_value", "status: observed/imputed/unresolved"],
        "source_semantics": {"joint_feedback_deg": "always absent: source q_actual is not an encoder measurement",
            "measurement_precision_mm": "absent: unknown-field covariance is not instrument precision",
            "data_quality": "absent: not supplied by v4", "batch_token": "absent: not supplied by v4",
            "actual_orientation_wxyz": "synthetic actual orientation, visible only for support if profile allows",
            "full": "all source-supported optional information; genuinely absent fields remain null"},
        "target_semantics": {"position": "conditional mean from known contributions plus unknown_mean",
            "observed_position": "single noisy draw retained as separate target",
            "orientation": "rotvec(R_actual@R_ideal.T) degrees, common output frame",
            "unknown_covariance": "reserved distribution truth; uncertainty is a later stage"},
        "sampling": "all profiles share the same sampled records per scene/budget/episode; masks differ",
        "support_pose_budget": "--support-poses k uses k poses for the support record budget; default one record per pose",
        "mixed_missing_rate": "probability per hierarchical masking decision; actual fraction is reported per task",
        "load_tokens": "random opaque local names; not mass ranks; source IDs are metadata only",
        "scope": "scene completion shared across queries; load completion shared within each group",
        "profiles": list(PROFILES)}


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--split-seed", type=int, default=20261117,
                        help="independent scene split seed; unchanged when support sampling seed changes")
    parser.add_argument("--support-sizes", nargs="+", default=["8", "16", "32", "64"])
    parser.add_argument("--support-poses", type=int, default=None,
                        help="unique support poses; default equals support record budget")
    parser.add_argument("--query-size", type=int, default=16)
    parser.add_argument("--profiles", nargs="+", default=list(PROFILES))
    parser.add_argument("--episodes-per-scene", type=int, default=1)
    parser.add_argument("--missing-rate", type=float, default=0.5)
    parser.add_argument("--near-deg", type=float, default=0.5)
    args = parser.parse_args(argv)
    args.support_sizes = [int(v) for item in args.support_sizes for v in item.split(",")]
    args.profiles = [v for item in args.profiles for v in item.split(",")]
    if not args.support_sizes or min(args.support_sizes) < 1 or args.query_size < 1 or args.episodes_per_scene < 1:
        parser.error("support/query/episode counts must be positive")
    if args.support_poses is not None and not 1 <= args.support_poses <= min(args.support_sizes):
        parser.error("support-poses must be positive and at most each support record budget")
    if not 0 <= args.missing_rate <= 1 or not math.isfinite(args.near_deg) or args.near_deg < 0:
        parser.error("missing-rate must be in [0,1]; near-deg must be nonnegative")
    if len(set(args.profiles)) != len(args.profiles) or set(args.profiles)-set(PROFILES):
        parser.error("profiles must be distinct names from " + ",".join(PROFILES))
    if len(set(args.support_sizes)) != len(args.support_sizes):
        parser.error("support sizes must be distinct")
    return args


def main(argv=None):
    args = arguments(argv)
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists() or output == source or output in source.parents or source in output.parents:
        raise ValueError("Output must be a new directory outside the source dataset tree")
    scene_paths = sorted((source / "scenes").glob("*.json"))
    if not scene_paths:
        raise ValueError("No source scenes found")
    model_path = source / "robot_models.json"
    models = json.loads(model_path.read_text(encoding="utf-8-sig"))
    fingerprints = {"robot_models.json": digest(model_path)}
    for scene_path in scene_paths:
        fingerprints[scene_path.relative_to(source).as_posix()] = digest(scene_path)
        csv_path = source / "data" / (scene_path.stem + ".csv")
        fingerprints[csv_path.relative_to(source).as_posix()] = digest(csv_path)
    assignments = split_scenes([p.stem for p in scene_paths], args.split_seed)
    config = {"seed": args.seed, "split_seed": args.split_seed,
        "support_sizes": args.support_sizes, "query_size": args.query_size,
        "support_poses": args.support_poses,
        "profiles": args.profiles, "episodes_per_scene": args.episodes_per_scene,
        "missing_rate": args.missing_rate, "near_deg": args.near_deg,
        "split_ratios": dict(zip(SPLITS, (0.7, 0.1, 0.1, 0.1)))}
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="."+output.name+"-staging-", dir=output.parent))
    handles = {split: (stage / f"{split}.jsonl").open("x", encoding="utf-8", newline="\n") for split in SPLITS}
    counts = {split: 0 for split in SPLITS}
    summaries = []
    try:
        for path in scene_paths:
            data = read_scene(source, path, models)
            groups = pose_groups(data[2], data[3], args.near_deg)
            split = assignments[path.stem]
            for n_support in args.support_sizes:
                for episode in range(args.episodes_per_scene):
                    for profile in args.profiles:
                        task = make_task(data, groups, split, args.seed, n_support,
                                         args.query_size, episode, profile, args.missing_rate, args.support_poses)
                        handles[split].write(dumps(task, separators=(",", ":"))+"\n")
                        counts[split] += 1
            summaries.append({"scene_id": path.stem, "split": split, "source_rows": len(data[2]),
                              "unique_poses": len(data[3]), "pose_clusters": len(groups)})
    finally:
        for handle in handles.values():
            handle.close()
    for relative, expected in fingerprints.items():
        if digest(source / relative) != expected:
            raise ValueError("Source changed during export: " + relative)
    manifest = {"schema_version": VERSION, "config": config,
        "config_sha256": hashlib.sha256(dumps(config, sort_keys=True).encode()).hexdigest(),
        "source_sha256": fingerprints, "scene_assignments": assignments,
        "scenes": summaries, "task_counts": counts, "total_tasks": sum(counts.values()),
        "source_rows_validated": sum(s["source_rows"] for s in summaries),
        "validation": {"source_fingerprints_unchanged": True, "all_source_rows_checked": True,
            "input_whitelists_and_masks": True, "position_and_orientation_closure": True,
            "support_query_cluster_disjoint": True},
        "dataset_note": "Task adapter demonstration; source scene count and held-out coverage determine statistical adequacy",
        "script_sha256": digest(Path(__file__)),
        "output_sha256": {f"{s}.jsonl": digest(stage / f"{s}.jsonl") for s in SPLITS}}
    (stage / "schema.json").write_text(dumps(schema_description(), indent=2)+"\n", encoding="utf-8")
    (stage / "manifest.json").write_text(dumps(manifest, indent=2)+"\n", encoding="utf-8")
    os.rename(stage, output)  # Existing destinations are rejected; sources are never changed.
    print(dumps({"output": str(output), "tasks": sum(counts.values()),
                 "source_rows_validated": manifest["source_rows_validated"], "task_counts": counts}, indent=2))


if __name__ == "__main__":
    main()
