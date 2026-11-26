"""Write a reproducible multi-model scene plan; never start Isaac Sim.

Default plans are admission plans. Use --require-native for a production plan
after each model has passed the complete physical-generation qualification.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
import math
from pathlib import Path
import random


VERSION = "multi_model_scene_plan_v1"
SPLITS = ("train", "development", "calibration", "test")
PASSED_NATIVE = {"v4_full_generation_validated", "full_generation_validated"}
GENERATION_CONTRACT = {"poses_per_scene": 200, "payload_mass_fractions": [0, .1, .25, .4, .5],
    "repeat_range": [1, 3], "payload_com_flange_mm": [0, 0, 50],
    "pose_sampling": "full_finite_joint_limits_with_native_collision_and_floor_rejection",
    "error_mechanism": "fixed_installation_joint_offsets_equivalent_compliance_unknown_field_v4",
    "label_rule": "known_sources_shapley_plus_additive_unknown_position_mean"}


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(encode(parts).encode()).digest()[:8], "big") & ((1 << 63) - 1)


def allocation(total, keys):
    """Deterministic equal allocation, differing by at most one scene."""
    ordered = sorted(keys)
    return {key: total // len(ordered) + int(i < total % len(ordered))
            for i, key in enumerate(ordered)}


def quotas(models, per_model, total, method):
    if method == "per_model":
        return {m["key"]: per_model for m in models}
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for model in models:
        grouped[model["brand"]][model["family"]][model["kinematic_group"]].append(model["key"])
    result = {}
    for brand, budget in allocation(total, grouped).items():
        for family, family_budget in allocation(budget, grouped[brand]).items():
            for geometry, geometry_budget in allocation(family_budget, grouped[brand][family]).items():
                result.update(allocation(geometry_budget, grouped[brand][family][geometry]))
    if min(result.values()) < 1:
        raise ValueError("Balanced quota gives an empty model; increase the total budget")
    return result


def split_groups(models, split_seed, granularity):
    """A structural-family holdout never divides one family across splits."""
    # Join exact static kinematic signatures even across different marketing families.
    parent = {m["key"]: m["key"] for m in models}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for i, first in enumerate(models):
        for second in models[:i]:
            related = first["kinematic_group"] == second["kinematic_group"]
            related |= granularity == "family" and first["split_group"] == second["split_group"]
            if related:
                parent[find(first["key"])] = find(second["key"])
    canonical = {}
    for model in models:
        representative = find(model["key"])
        canonical.setdefault(representative, []).append(model["key"])
    group_for = {key: min(keys) for keys in canonical.values() for key in keys}
    groups = sorted(set(group_for.values()))
    random.Random(stable_seed(split_seed, granularity)).shuffle(groups)
    ratios = (0.7, 0.1, 0.1, 0.1)
    counts = [int(len(groups) * ratio) for ratio in ratios]
    ranks = sorted(range(4), key=lambda i: (len(groups) * ratios[i] - counts[i], -i), reverse=True)
    for i in ranks[:len(groups) - sum(counts)]:
        counts[i] += 1
    assigned = {}
    start = 0
    for name, count in zip(SPLITS, counts):
        for group in groups[start:start + count]:
            assigned[group] = name
        start += count
    return {m["key"]: assigned[group_for[m["key"]]] for m in models}


def physical_spec(model, seed):
    """Bind intended physical generation independently of plan quota/order/split."""
    policy = model.get("synthetic_error_policy") or {}
    return {"asset_sha256": model["asset_sha256"],
        "randomization_identity": model.get("randomization_identity", model["key"]),
        "global_seed": seed, "generation_contract": GENERATION_CONTRACT,
        "arm_joint_names": model["arm_joint_names"], "tcp_definition": model.get("tcp_definition"),
        "reference_payload_kg": model.get("reference_payload_kg"),
        "synthetic_error_policy": {key: policy.get(key) for key in
            ("model_mean_error_target_mm", "scene_target_factor_range", "repeat_noise_principal_std_bounds_mm")}}


def physical_scene_split(spec_id, instance, split_seed):
    # Each complete ten-instance block has 7/1/1/1; quota changes cannot move a reused instance.
    block, position = divmod(instance - 1, 10)
    labels = ["train"] * 7 + ["development", "calibration", "test"]
    random.Random(stable_seed(split_seed, spec_id, block, "scene_split")).shuffle(labels)
    return labels[position]


def production_requirements(model):
    missing = []
    if model.get("static_status") != "six_revolute_serial_chain_verified" or not model.get("asset_sha256"):
        missing.append("static_six_revolute_asset_validation")
    if not isinstance(model.get("reference_payload_kg"), (int, float)) or model["reference_payload_kg"] <= 0:
        missing.append("verified_reference_payload")
    if len(model.get("arm_joint_names") or []) != 6:
        missing.append("six_joint_chain")
    if not model.get("tcp_definition"):
        missing.append("tcp_definition")
    if model.get("native_status") not in PASSED_NATIVE:
        missing.append("full_generation_qualification")
    policy = model.get("synthetic_error_policy") or {}
    target = policy.get("model_mean_error_target_mm")
    noise = policy.get("repeat_noise_principal_std_bounds_mm")
    if (not isinstance(target, (int, float)) or not math.isfinite(target) or target <= 0
            or not isinstance(noise, list) or len(noise) != 2
            or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in noise)
            or not 0 < noise[0] <= noise[1]):
        missing.append("synthetic_error_magnitude_and_repeat_noise_policy")
    if model.get("selection_status") in ("excluded", "deferred"):
        missing.append("admission_selection")
    return missing


def interleave(items, models):
    by_model = {model["key"]: deque(items[model["key"]]) for model in models}
    by_brand = defaultdict(lambda: defaultdict(list))
    for model in models:
        by_brand[model["brand"]][model["family"]].append(model["key"])
    family_queues = {brand: {family: deque(sorted(keys)) for family, keys in families.items()}
                     for brand, families in by_brand.items()}
    family_order = {brand: deque(sorted(families)) for brand, families in by_brand.items()}
    brands = deque(sorted(by_brand))
    while brands:
        brand = brands.popleft()
        families = family_order[brand]
        family = families.popleft()
        queue = family_queues[brand][family]
        key = queue.popleft()
        yield by_model[key].popleft()
        if by_model[key]:
            queue.append(key)
        if queue:
            families.append(family)
        if families:
            brands.append(brand)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path(__file__).with_name("model_registry.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models", nargs="+", help="model keys, space- or comma-separated")
    parser.add_argument("--list", action="store_true")
    quota = parser.add_mutually_exclusive_group()
    quota.add_argument("--scenes-per-model", type=int,
                       help="per-model quota; requires --allocation per_model")
    quota.add_argument("--total-scenes", type=int,
                       help="total budget; requires brand_family_balanced allocation")
    parser.add_argument("--allocation", choices=("per_model", "brand_family_balanced"), default="brand_family_balanced")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--start-instance", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--split-seed", type=int, default=20261117)
    parser.add_argument("--require-native", action="store_true")
    parser.add_argument("--reuse-plan", type=Path, nargs="+", default=[],
                        help="prior plan directories; match physical identities and reject conflicting splits")
    args = parser.parse_args(argv)
    if args.allocation == "per_model":
        if args.total_scenes is not None:
            parser.error("--total-scenes requires brand_family_balanced allocation")
        args.scenes_per_model = 100 if args.scenes_per_model is None else args.scenes_per_model
    else:
        if args.scenes_per_model is not None:
            parser.error("--scenes-per-model requires --allocation per_model")
        args.total_scenes = 4300 if args.total_scenes is None else args.total_scenes
    if (args.scenes_per_model is not None and args.scenes_per_model < 1) or (args.total_scenes is not None and args.total_scenes < 1) or args.batch_size < 1 or args.start_instance < 1:
        parser.error("scene count, batch size, and start instance must be positive")
    if not args.list and args.output is None:
        parser.error("--output is required unless --list is used")
    return args


def main(argv=None):
    args = arguments(argv)
    registry = json.loads(args.registry.read_text(encoding="utf-8-sig"))
    models = [m for m in registry["models"] if m.get("selection_status") != "excluded"]
    if args.models:
        selected = [key for part in args.models for key in part.split(",")]
        if len(selected) != len(set(selected)):
            raise ValueError("Duplicate model keys")
        unknown = set(selected) - {m["key"] for m in models}
        if unknown:
            raise ValueError("Unknown or excluded models: " + ", ".join(sorted(unknown)))
        models = [m for m in models if m["key"] in selected]
    if not models or len({m["key"] for m in models}) != len(models):
        raise ValueError("Empty or duplicate registry model set")
    if args.list:
        print(json.dumps([{**{k: m[k] for k in ("key", "brand", "family", "native_status")},
                           "production_missing": production_requirements(m)} for m in models], indent=2))
        return
    output = args.output.resolve()
    if output.exists():
        raise ValueError("Output must be a new directory")
    missing = {m["key"]: production_requirements(m) for m in models}
    if args.require_native and any(missing.values()):
        raise ValueError("Production admission incomplete: " + encode({k: v for k, v in missing.items() if v}))
    registry_hash = hashlib.sha256(args.registry.read_bytes()).hexdigest()
    config = {"seed": args.seed, "split_seed": args.split_seed, "scenes_per_model": args.scenes_per_model,
              "total_scenes": args.total_scenes,
              "allocation": args.allocation, "batch_size": args.batch_size,
              "start_instance": args.start_instance, "require_native": args.require_native,
              "models": sorted(m["key"] for m in models), "registry_sha256": registry_hash,
              "reuse_plan_scene_sha256": [hashlib.sha256((prior / "scenes.jsonl").read_bytes()).hexdigest()
                                         for prior in args.reuse_plan]}
    dataset_id = "exp_" + hashlib.sha256(encode(config).encode()).hexdigest()[:12]
    counts = quotas(models, args.scenes_per_model, args.total_scenes, args.allocation)
    family_split = split_groups(models, args.split_seed, "family")
    model_split = split_groups(models, args.split_seed, "model")
    items = {}
    for model in models:
        key = model["key"]
        spec = physical_spec(model, args.seed)
        spec_id = hashlib.sha256(encode(spec).encode()).hexdigest()
        items[key] = []
        for offset in range(counts[key]):
            instance = args.start_instance + offset
            physical_id = "phys_" + hashlib.sha256(encode([spec_id, instance]).encode()).hexdigest()
            items[key].append({"scene_id": f"{dataset_id}_{key}_i{instance:06d}",
                "physical_instance_id": physical_id, "physical_spec_sha256": spec_id,
                "model_key": key, "brand": model["brand"], "family": model["family"],
                "kinematic_group": model["kinematic_group"],
                "instance_index": instance, "scene_seed": stable_seed(physical_id, "scene"),
                "repeat_seed": stable_seed(physical_id, "repeat"),
                "noise_seed": stable_seed(physical_id, "noise"),
                "target_seed": stable_seed(physical_id, "target"),
                "asset_relative_path": model["asset_relative_path"],
                "reference_payload_kg": model.get("reference_payload_kg"),
                "production_ready": not missing[key], "admission_missing": missing[key],
                "evaluation_splits": {"seen_model_scene_holdout": physical_scene_split(spec_id, instance, args.split_seed),
                                      "unseen_model_holdout": model_split[key],
                                      "unseen_family_holdout": family_split[key]}})
    ordered = list(interleave(items, models))
    ids = [item["scene_id"] for item in ordered]
    if len(set(ids)) != len(ids) or len({item["scene_seed"] for item in ordered}) != len(ordered):
        raise ValueError("Scene ID or 63-bit RNG seed collision; change seed namespace")
    physical_ids = {item["physical_instance_id"] for item in ordered}
    if len(physical_ids) != len(ordered):
        raise ValueError("Model aliases produced duplicate physical instances in one plan")
    reused = set()
    prior_by_id = {}
    for prior in args.reuse_plan:
        with (prior / "scenes.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if "physical_instance_id" not in record:
                    raise ValueError("Prior plan lacks physical identity; it needs a fresh identity-aware export")
                identity = record["physical_instance_id"]
                if identity in prior_by_id and prior_by_id[identity]["evaluation_splits"] != record["evaluation_splits"]:
                    raise ValueError("Conflicting split assignments across prior plans: " + identity)
                prior_by_id[identity] = record
    for item in ordered:
        previous = prior_by_id.get(item["physical_instance_id"])
        if previous:
            if previous["evaluation_splits"] != item["evaluation_splits"]:
                raise ValueError("A reused physical instance would cross a split; preserve the global split manifest")
            if any(previous[k] != item[k] for k in ("scene_seed", "repeat_seed", "noise_seed", "target_seed")):
                raise ValueError("A reused physical identity has incompatible RNG streams")
            reused.add(item["physical_instance_id"])
            item["reused_from_prior_plan"] = True
    output.mkdir(parents=True)
    with (output / "scenes.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
        for index, item in enumerate(ordered):
            item["batch_id"] = index // args.batch_size
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    batches = []
    for start in range(0, len(ordered), args.batch_size):
        batch = ordered[start:start + args.batch_size]
        batches.append({"batch_id": start // args.batch_size, "start_line_0based": start,
                        "scene_count": len(batch), "models": dict(Counter(x["model_key"] for x in batch)),
                        "production_ready_count": sum(x["production_ready"] for x in batch)})
    summary = {"schema_version": VERSION, "dataset_id": dataset_id, "config": config,
        "mode": "production_plan" if args.require_native else "admission_plan",
        "status": "planned_only_not_generated", "model_count": len(models),
        "brand_count": len({m["brand"] for m in models}),
        "family_count": len({m["split_group"] for m in models}),
        "distinct_kinematic_groups": len({m["kinematic_group"] for m in models}),
        "scene_count": len(ordered), "model_scene_quotas": counts,
        "brand_scene_counts": dict(Counter(item["brand"] for item in ordered)),
        "source_rows_per_scene": {"minimum": 1000, "expected": 2000, "maximum": 3000},
        "estimated_rows": {"minimum": len(ordered)*1000, "expected": len(ordered)*2000,
                           "maximum": len(ordered)*3000},
        "fixed_generation_contract": GENERATION_CONTRACT,
        "physical_instance_identity_policy": {
            "physical_instance_id": "global intended instance identity bound to asset, physical spec, seed, canonical model identity, instance",
            "scene_id": "plan-row identifier only; changing plan does not make a repeated physical instance independent",
            "merge_rule": "deduplicate physical_instance_id and preserve one global split manifest before merging plans",
            "reuse_check": "pass --reuse-plan PRIOR_DIR to check physical overlap and reject split conflicts",
            "runtime_rule": "generator must execute and store this exact physical spec and RNG contract; physical plan IDs alone are not generated-data evidence",
            "pending_policy": "confirming a pending TCP/error policy changes physical identity; regenerate plans after admission is finalized"},
        "reused_physical_scene_count": len(reused), "new_physical_scene_count": len(physical_ids - reused),
        "new_expected_rows": len(physical_ids - reused) * 2000,
        "admission_missing_by_model": {key: value for key, value in missing.items() if value},
        "evaluation_protocol": {"seen_model_scene_holdout": "within each model, split independent scenes",
            "unseen_model_holdout": "entire model and every matching static kinematic signature held out together",
            "unseen_family_holdout": "join family groups and matching kinematic signatures, then hold out whole components",
            "split_ratios": dict(zip(SPLITS, [.7, .1, .1, .1])),
            "small_sample_note": "Small group counts can leave a split empty; report actual group coverage."},
        "family_split_by_model": family_split, "model_split_by_model": model_split,
        "scene_file_sha256": hashlib.sha256((output / "scenes.jsonl").read_bytes()).hexdigest(),
        "planner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "batches": batches}
    (output / "plan_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("mode", "model_count", "brand_count", "family_count", "scene_count", "estimated_rows")}, indent=2))


if __name__ == "__main__":
    main()
