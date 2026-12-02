"""Read-only completeness audit of existing frozen G/E/R production shards.

This command never calls a physics solver or generates data. Reports must go to
a new directory outside the dataset. --quick is a receipt-only progress snapshot,
never a final PASS. A full audit reads and verifies every committed NPZ.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True

import numpy as np


SOURCES = ("G", "E", "R")
SHARDS = {"observations.npz", "truth.npz", "episodes.npz"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False) + "\n", encoding="utf-8")


def compare_inventory(expected, discovered):
    expected, discovered = set(expected), set(discovered)
    return {"missing": sorted(expected - discovered), "extra": sorted(discovered - expected)}


def check_receipt(receipt, request, parameters, covariance, length, quotas, observations):
    """Check persisted provenance and physical gates without rerunning physics."""
    if receipt.get("request") != request:
        raise ValueError("Receipt request differs from frozen model/slot/role/hashes/seeds")
    if type(receipt.get("observations")) is not int or receipt["observations"] != observations:
        raise ValueError(f"Incorrect observation count: expected {observations}")
    if set(receipt.get("shards", {})) != SHARDS:
        raise ValueError("Expected exactly three named NPZ checksums")
    if not all(re.fullmatch(r"[0-9a-f]{64}", value) for value in receipt["shards"].values()):
        raise ValueError("Invalid shard SHA-256")
    sample = receipt.get("sample", {})
    if sample.get("complete") is not True or sample.get("counts") != quotas:
        raise ValueError("Incomplete frozen configuration sampling quotas")
    energy = np.array([receipt["energy_mm2"][source] for source in SOURCES], dtype=float)
    if not np.isfinite(energy).all() or np.any(energy < 0) or energy.sum() <= 0:
        raise ValueError("Invalid source energies")
    g = np.asarray(receipt.get("G"), dtype=float)
    actual_covariance = np.asarray(receipt.get("R_covariance"), dtype=float)
    if g.shape != (30,) or not np.isfinite(g).all():
        raise ValueError("Invalid actual 30-dimensional G parameters")
    if not np.array_equal(actual_covariance, np.asarray(covariance)) or receipt.get("R_length") != list(length):
        raise ValueError("Actual R covariance or lengths differ from frozen configuration")
    static = receipt.get("static", {})
    if static.get("status") != "PASS" or static.get("legal_all_states") is not True:
        raise ValueError("Static or joint-limit gate failed")
    for key in ("alpha", "beta_rad", "dref_rad"):
        if static.get(key) != parameters[key]:
            raise ValueError(f"Actual physical parameter differs: {key}")
    stiffness = np.asarray(static.get("k_nm_rad"), dtype=float)
    delta = np.asarray(static.get("dmax_per_joint_rad"), dtype=float)
    if stiffness.shape != (6,) or not np.isfinite(stiffness).all() or np.any(stiffness <= 0):
        raise ValueError("Invalid actual six-axis stiffness")
    if delta.shape != (6,) or not np.isfinite(delta).all() or np.any(delta < 0) or delta.max() >= .01:
        raise ValueError("Small-deformation gate failed")
    margin, residual, closure = (float(static[key]) for key in
                                ("tangent_scaled_min", "equilibrium_residual_max_rad", "closure_max_mm_or_rad"))
    if not np.isfinite([margin, residual, closure]).all() or not (
            margin > 0 and 0 <= residual <= 1e-10 and 0 <= closure < 1e-8):
        raise ValueError("Stability/residual/closure gate failed")
    if type(receipt.get("bytes")) is not int or receipt["bytes"] <= 0:
        raise ValueError("Invalid recorded shard byte count")


def aggregate_sources(records, bootstrap=1000, seed=532202612):
    """First pool equal-sized installations within model, then average ratios.

    Observation-pooled and mean-installation ratios are separate estimands.
    Accepting inconsistent observation counts here would silently change weights.
    """
    models = defaultdict(list)
    for row in records:
        if row["observations"] != 7200:
            raise ValueError("Source aggregation requires 7200 observations per installation")
        models[row["model"]].append([row["energy_mm2"][key] for key in SOURCES])
    if not models:
        return {"models": {}, "equal_model_ratios": None, "observation_pooled_ratios": None,
                "mean_installation_ratios": None, "R_max_model": None, "R_max": None,
                "R_min_rms_mm": None, "R_max_rms_mm": None, "R_rms_max_min_ratio": None}
    statistics = {}
    all_energy = []
    for model, values in sorted(models.items()):
        energy = np.asarray(values, dtype=float)
        if not np.isfinite(energy).all() or (energy < 0).any() or (energy.sum(axis=1) <= 0).any():
            raise ValueError("Non-finite, negative or empty installation source energy")
        all_energy.append(energy)
        mean = energy.mean(axis=0)
        ratios = mean / mean.sum()
        row = dict(installations=len(energy), energy_mm2=dict(zip(SOURCES, mean.tolist())),
                   ratios=dict(zip(SOURCES, ratios.tolist())),
                   source_rms_mm=dict(zip(SOURCES, np.sqrt(mean).tolist())),
                   mean_installation_ratios=dict(zip(SOURCES, (energy / energy.sum(axis=1)[:, None]).mean(axis=0).tolist())))
        row["R_bootstrap_95pct"] = None
        if bootstrap and len(energy) >= 2:
            entropy = int.from_bytes(hashlib.sha256(model.encode("utf-8")).digest()[:8], "big")
            rng = np.random.default_rng(np.random.SeedSequence([seed, entropy]))
            samples = energy[rng.integers(len(energy), size=(bootstrap, len(energy)))].mean(axis=1)
            row["R_bootstrap_95pct"] = np.quantile(samples[:, 2] / samples.sum(axis=1), [.025, .975]).tolist()
        statistics[model] = row
    pooled = np.concatenate(all_energy)
    overall_energy = pooled.mean(axis=0)
    equal = np.mean([list(row["ratios"].values()) for row in statistics.values()], axis=0)
    rmax_model = max(statistics, key=lambda name: statistics[name]["ratios"]["R"])
    r_rms = [row["source_rms_mm"]["R"] for row in statistics.values()]
    return dict(models=statistics, equal_model_ratios=dict(zip(SOURCES, equal.tolist())),
                observation_pooled_ratios=dict(zip(SOURCES, (overall_energy / overall_energy.sum()).tolist())),
                mean_installation_ratios=dict(zip(SOURCES, (pooled / pooled.sum(axis=1)[:, None]).mean(axis=0).tolist())),
                R_max_model=rmax_model, R_max=statistics[rmax_model]["ratios"]["R"],
                R_min_rms_mm=min(r_rms), R_max_rms_mm=max(r_rms),
                R_rms_max_min_ratio=max(r_rms) / min(r_rms) if min(r_rms) > 0 else None)


def completion_status(*, quick, expected_count, valid_count, missing, extra, failures, observed, expected_observed):
    if quick:
        return "PROGRESS_ONLY"
    if (valid_count != expected_count or missing or extra or failures or observed != expected_observed):
        return "FAIL"
    return "PASS"


def write_partitioned(output, rows, prefix="installation_manifest", max_rows=1000):
    """Keep every text artifact below the repository's 5 MiB payload ceiling."""
    result, stream, size, count, path = [], None, 0, 0, None
    try:
        for row in rows:
            encoded = (json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
            if len(encoded) > 4 * 1024 * 1024:
                raise ValueError("Single manifest entry exceeds lightweight report limit")
            if stream is None or count >= max_rows or size + len(encoded) > 4 * 1024 * 1024:
                if stream is not None:
                    stream.close()
                    result.append(dict(path=path.name, rows=count, bytes=size, sha256=sha256(path)))
                path = output / f"{prefix}-{len(result) + 1:03d}.jsonl"
                stream, size, count = path.open("xb"), 0, 0
            stream.write(encoded)
            size += len(encoded)
            count += 1
    finally:
        if stream is not None:
            stream.close()
    if path is not None:
        result.append(dict(path=path.name, rows=count, bytes=size, sha256=sha256(path)))
    return result


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_generator(source_root):
    path = source_root / "docs/geu_v5_3_2/production_generator.py"
    spec = importlib.util.spec_from_file_location("audited_production_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_deployment(source_root, code_commit, critical_paths):
    """Verify provenance against the immutable release, not a CLI assertion."""
    path = source_root / "DEPLOYMENT_MANIFEST.json"
    errors = []
    if not path.is_file() or path.is_symlink():
        return None, ["Missing regular release DEPLOYMENT_MANIFEST.json"]
    manifest = read_json(path)
    if manifest.get("commit") != code_commit:
        errors.append("Deployment manifest commit differs from --code-commit")
    rows = manifest.get("files", [])
    declared = {row["path"]: row for row in rows}
    if len(declared) != len(rows):
        errors.append("Duplicate declared release paths")
    for name, row in declared.items():
        target = source_root / name
        try:
            if target.is_symlink() or source_root not in target.resolve().parents:
                raise ValueError("Release file escapes the immutable directory")
            if not target.is_file() or sha256(target) != row["sha256"]:
                errors.append("Release checksum mismatch: " + name)
        except (OSError, ValueError) as exc:
            errors.append(f"Release file {name}: {type(exc).__name__}: {exc}")
    for item in critical_paths:
        try:
            relative = item.relative_to(source_root).as_posix()
        except ValueError:
            errors.append("Generation input outside the deployed release: " + str(item))
            continue
        if relative not in declared:
            errors.append("Generation input is not in the release manifest: " + relative)
    return dict(commit=manifest.get("commit"), sha256=sha256(path), declared_files=len(declared)), errors


def check_episode_indices(directory, runtime, model, receipt):
    """Rebuild only grouping/indices from stored q, never physics or GP draws."""
    from geu_v5.installation import MODES
    from geu_v5.tasks import BUDGETS, configuration_groups
    from same_field import Installation

    bounds = np.deg2rad(np.asarray(runtime.assets[model][1]["audit"]["limits"], dtype=float))
    pairs = {frozenset((int(a), int(b))) for a, b, *_ in receipt["sample"]["inverse_pairs"]}
    with np.load(directory / "observations.npz", allow_pickle=False) as public, np.load(
            directory / "episodes.npz", allow_pickle=False) as saved:
        expected_keys = {"budgets"} | {f"fold{fold}_R{repeats}_{side}"
                                      for fold in (0, 1) for repeats in (1, 2, 3)
                                      for side in ("support", "query")}
        if set(saved.files) != expected_keys:
            raise ValueError("Unexpected saved Experiment A index fields")
        arrays = {key: saved[key] for key in saved.files}
        np.testing.assert_array_equal(arrays["budgets"], BUDGETS)
        groups, equiv, near = configuration_groups(public["q_rad"], MODES, np.ptp(bounds, axis=1), pairs)
        proxy = SimpleNamespace(groups=groups, equiv=equiv, near=near, pairs=pairs)
        checked = 0
        for expected in Installation.episodes(proxy, receipt["request"]["seeds"]["episode"]):
            key = f"fold{expected.fold}_R{expected.repeats}"
            support, query = arrays[key + "_support"], arrays[key + "_query"]
            for values in (support, query):
                if values.ndim != 2 or values.shape[1] != 3 or values.dtype.kind not in "iu":
                    raise ValueError("Episode indices must be integer q/load/repeat triples")
                if (values < 0).any() or (values >= [400, 6, expected.repeats]).any():
                    raise ValueError("Episode index exceeds the stored observation range")
            if support.shape != (512, 3):
                raise ValueError("Expected the complete 512-row nested support ordering")
            np.testing.assert_array_equal(support[:expected.budget], expected.support)
            np.testing.assert_array_equal(query, expected.query)
            checked += 1
        if checked != 2 * 3 * len(BUDGETS):
            raise ValueError("Incomplete episode folds/repeats/support budgets")
    return checked


def audit_installation(key, request, dataset, runtime, generator, quick, quotas, observations, conditions):
    """Read one installation; return its evidence without mutating shared totals."""
    directory = dataset / key
    entry = dict(directory=key, model=request["model"], fk_signature=request["fk_signature"],
                 structure=request["structure"], slot=request["slot"], role=request["role"])
    try:
        if directory.is_symlink() or (directory / "receipt.json").is_symlink():
            raise ValueError("Dataset shard/receipt must not be a symbolic link")
        receipt = read_json(directory / "receipt.json")
        field = runtime.spec(request["model"])
        check_receipt(receipt, request, runtime.p, field.covariance, field.length, quotas, observations)
        episode_count = 0
        if not quick:
            for name in SHARDS:
                if (directory / name).is_symlink():
                    raise ValueError("NPZ shard must not be a symbolic link")
            generator.validate_shard(directory, receipt)
            episode_count = check_episode_indices(directory, runtime, request["model"], receipt)
            actual_bytes = sum((directory / name).stat().st_size for name in SHARDS)
            if actual_bytes != receipt["bytes"]:
                raise ValueError("Recorded NPZ byte count differs from files")
        else:
            actual_bytes = receipt["bytes"]
        record = dict(model=request["model"], role=request["role"], observations=observations,
                      energy_mm2=receipt["energy_mm2"])
        static = receipt["static"]
        entry.update(status="RECEIPT_ONLY" if quick else "VERIFIED", observations=observations,
                     conditions=conditions, bytes=actual_bytes, energy_mm2=receipt["energy_mm2"],
                     receipt_sha256=sha256(directory / "receipt.json"), shards=receipt["shards"],
                     static_status=static["status"])
        return dict(entry=entry, record=record, static=static, actual_bytes=actual_bytes,
                    episode_count=episode_count, error=None)
    except Exception as exc:
        entry.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        return dict(entry=entry, record=None, static=None, actual_bytes=0, episode_count=0,
                    error=dict(directory=key, model=request["model"], slot=request["slot"], error=entry["error"]))


_AUDIT_CONTEXT = None


def initialize_audit_worker(source_root, protocol, manifest, dataset, quick):
    global _AUDIT_CONTEXT
    generator = load_generator(source_root)
    runtime = generator.Runtime(source_root, protocol, manifest)
    from geu_v5.sampling import QUOTAS
    conditions = runtime.recipe["configurations_per_installation"] * runtime.recipe["loads_per_configuration"]
    observations = conditions * runtime.recipe["repeats_per_condition"]
    _AUDIT_CONTEXT = (dataset, runtime, generator, quick, QUOTAS, observations, conditions)


def run_audit_job(job):
    if _AUDIT_CONTEXT is None:
        raise RuntimeError("Audit worker was not initialized")
    return audit_installation(*job, *_AUDIT_CONTEXT)


def ordered_audit_results(jobs, initargs, workers):
    """Preserve manifest order and therefore every floating point aggregation."""
    if workers == 1:
        initialize_audit_worker(*initargs)
        yield from map(run_audit_job, jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize_audit_worker,
                                 initargs=initargs) as pool:
            yield from pool.map(run_audit_job, jobs, chunksize=1)


def expected_fingerprint(runtime):
    return dict(protocol_sha256=sha256(runtime.protocol_path), manifest_sha256=sha256(runtime.manifest_path),
                generator_sha256=sha256(runtime.root / "docs/geu_v5_3_2/production_generator.py"),
                sampler_sha256=sha256(runtime.root / "docs/geu_v5_2/random_field.py"))


def check_fingerprint(dataset, fingerprint):
    marker = dataset / "generation_fingerprint.json"
    if marker.is_symlink() or not marker.is_file() or read_json(marker) != fingerprint:
        raise ValueError("Dataset generation fingerprint mismatch")


def expected_request(runtime, model, slot, fingerprint):
    group = runtime.assets[model][0]
    signature = group["signature"]
    seeds = {}
    for purpose in ("q", "R", "episode"):
        key = f"production|{signature}|{slot}|{purpose}".encode()
        seeds[purpose] = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    request = dict(model=model, fk_signature=signature, structure=group["structure"], slot=slot,
                   role=runtime.slots[model][slot], protocol_sha256=runtime.protocol_hash,
                   manifest_sha256=runtime.manifest_hash, generator_sha256=runtime.version_hash, seeds=seeds)
    if fingerprint is not None:
        rho = runtime.protocol["R"].get("repeat_shared_fraction", 0)
        payload = json.dumps(["ger-repeat-shared-v1", seeds["R"], signature, slot],
                             ensure_ascii=True, separators=(",", ":")).encode()
        shared = int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")
        request.update(repeat_shared_fraction=rho, R_shared_seed=shared if rho else None,
                       sampler_sha256=fingerprint["sampler_sha256"])
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source-root", "protocol", "manifest", "dataset", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--code-commit", required=True, help="Deployed published Git commit SHA (40 hex digits)")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=532202612)
    parser.add_argument("--workers", type=int, default=1, help="Parallel read-only installation auditors (default: 1)")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.code_commit):
        parser.error("--code-commit must be the exact deployed 40-digit lowercase Git SHA")
    if not 0 <= args.bootstrap <= 10000:
        parser.error("--bootstrap must be between 0 and 10000")
    if not 1 <= args.workers <= 64:
        parser.error("--workers must be between 1 and 64")
    for key in ("source_root", "protocol", "manifest", "dataset", "output"):
        setattr(args, key, getattr(args, key).resolve())
    if not args.dataset.is_dir():
        parser.error("Dataset directory does not exist")
    if args.output == args.dataset or args.dataset in args.output.parents:
        parser.error("Reports must be outside the dataset directory")
    if args.output == args.source_root or args.source_root in args.output.parents:
        parser.error("Reports must be outside the immutable code release")
    if args.output.exists():
        parser.error("Use a new report output directory; existing reports are never overwritten")
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    deployment, deployment_errors = check_deployment(
        args.source_root, args.code_commit,
        [args.protocol, args.manifest, args.source_root / "docs/geu_v5_3_2/production_generator.py"])
    generator = load_generator(args.source_root)
    runtime = generator.Runtime(args.source_root, args.protocol, args.manifest)
    if runtime.protocol.get("full_generation_authorized") is not True:
        parser.error("Formal production audit requires the approved production protocol")
    run_identity_path = args.dataset / "production_run_identity.json"
    run_identity = read_json(run_identity_path) if run_identity_path.exists() else None
    identity_errors = list(deployment_errors)
    if run_identity_path.is_symlink():
        identity_errors.append("Run identity must be a regular file")
    if run_identity is None:
        identity_errors.append("Missing production_run_identity.json; production version ownership is unverified")
    if run_identity is not None:
        expected_identity = dict(git_commit=args.code_commit, protocol_sha256=runtime.protocol_hash,
                                 manifest_sha256=runtime.manifest_hash, generator_sha256=runtime.version_hash,
                                 expected_installations=13000, expected_observations=93600000,
                                 output=str(args.dataset), release=str(args.source_root))
        for key, value in expected_identity.items():
            if run_identity.get("inputs", {}).get(key) != value:
                identity_errors.append(f"Run identity mismatch: {key}")
    fingerprint = None
    if hasattr(generator, "bind_output") or "repeat_shared_fraction" in runtime.protocol["R"]:
        fingerprint = expected_fingerprint(runtime)
        try:
            check_fingerprint(args.dataset, fingerprint)
        except (OSError, ValueError) as exc:
            identity_errors.append(str(exc))
        if "repeat_shared_fraction" in runtime.protocol["R"]:
            from launch_production import SHARED_FROZEN, SHARED_APPROVED, SHARED_FROZEN_HASH, verify_release
            from sync_common import SyncError
            expected_shared = dict(profile="repeat-shared", frozen_protocol=SHARED_FROZEN, approved_protocol=SHARED_APPROVED,
                                   frozen_protocol_sha256=SHARED_FROZEN_HASH, repeat_shared_fraction=0.3,
                                   sampler_sha256=fingerprint["sampler_sha256"])
            inputs = (run_identity or {}).get("inputs", {})
            if (runtime.protocol["R"]["repeat_shared_fraction"] != 0.3 or
                    args.protocol != args.source_root / SHARED_APPROVED or
                    any(inputs.get(k) != v for k, v in expected_shared.items())):
                identity_errors.append("Shared-field approval or run identity mismatch")
            try:
                verified = verify_release(args.source_root, "repeat-shared")
                if verified["protocol_sha256"] != runtime.protocol_hash:
                    identity_errors.append("Audited protocol differs from verified approval")
            except (SyncError, OSError, ValueError, KeyError) as exc:
                identity_errors.append(f"Shared-field approval validation failed: {exc}")
    expected = {}
    for name, (group, _) in runtime.assets.items():
        for slot in sorted(runtime.slots[name]):
            expected[f"{group['signature']}.{slot}"] = expected_request(runtime, name, slot, fingerprint)
    directories = {path.name for path in args.dataset.iterdir() if path.is_dir() and not path.name.startswith(".")}
    inventory = compare_inventory(expected, directories)
    missing_set = set(inventory["missing"])
    incomplete = [p.name for p in args.dataset.iterdir() if p.is_dir() and p.name.startswith(".")]
    recipe = runtime.recipe
    conditions = recipe["configurations_per_installation"] * recipe["loads_per_configuration"]
    observations = conditions * recipe["repeats_per_condition"]
    records, manifests, failures = [], [], []
    by_role = defaultdict(lambda: dict(installations=0, conditions=0, observations=0, bytes=0,
                                       **{source + "_energy_mm2": None for source in SOURCES},
                                       **{source + "_ratio": None for source in SOURCES}))
    expected_roles = Counter(request["role"] for request in expected.values())
    for role in expected_roles:
        by_role[role]
    physical = dict(max_deflection_rad=0.0, max_residual_rad=0.0, min_tangent_scaled=None,
                    max_closure_mm_or_rad=0.0, scope="Validated installation receipts only; no physics recomputation")
    episode_checks = 0
    jobs = [(key, request) for key, request in expected.items() if key not in missing_set]
    results = ordered_audit_results(jobs, (args.source_root, args.protocol, args.manifest,
                                         args.dataset, args.quick), args.workers)
    for index, (key, request) in enumerate(expected.items(), 1):
        entry = dict(directory=key, model=request["model"], fk_signature=request["fk_signature"],
                     structure=request["structure"], slot=request["slot"], role=request["role"])
        if key in missing_set:
            entry["status"] = "MISSING"
            manifests.append(entry)
            continue
        result = next(results)
        if result["entry"]["directory"] != key:
            raise RuntimeError("Parallel audit lost frozen manifest ordering")
        entry = result["entry"]
        if result["error"] is not None:
            failures.append(result["error"])
        else:
            records.append(result["record"])
            static = result["static"]
            episode_checks += result["episode_count"]
            physical["max_deflection_rad"] = max(physical["max_deflection_rad"], max(static["dmax_per_joint_rad"]))
            physical["max_residual_rad"] = max(physical["max_residual_rad"], static["equilibrium_residual_max_rad"])
            physical["max_closure_mm_or_rad"] = max(physical["max_closure_mm_or_rad"], static["closure_max_mm_or_rad"])
            previous = physical["min_tangent_scaled"]
            physical["min_tangent_scaled"] = min(previous, static["tangent_scaled_min"]) if previous is not None else static["tangent_scaled_min"]
            totals = by_role[request["role"]]
            for field_name, value in (("installations", 1), ("conditions", conditions),
                                      ("observations", observations), ("bytes", result["actual_bytes"])):
                totals[field_name] += value
        manifests.append(entry)
        if index % 100 == 0:
            print(json.dumps(dict(audited=index, expected=len(expected), valid=len(records), failed=len(failures),
                                  workers=args.workers, elapsed_s=time.perf_counter() - started), ensure_ascii=False), flush=True)
    # Exhaust the iterator so ProcessPoolExecutor shuts down before reporting.
    if next(results, None) is not None:
        raise RuntimeError("Unexpected extra audit worker result")
    stats = aggregate_sources(records, bootstrap=0 if args.quick else args.bootstrap, seed=args.bootstrap_seed)
    for role, totals in by_role.items():
        if not totals["installations"]:
            continue
        energy = np.array([[row["energy_mm2"][key] for key in SOURCES]
                           for row in records if row["role"] == role]).mean(axis=0)
        for source, mean_energy, ratio in zip(SOURCES, energy, energy / energy.sum()):
            totals[source + "_energy_mm2"] = float(mean_energy)
            totals[source + "_ratio"] = float(ratio)
    observed = sum(row["observations"] for row in records)
    completeness = completion_status(quick=args.quick, expected_count=len(expected), valid_count=len(records),
                                     missing=inventory["missing"], extra=inventory["extra"], failures=failures + identity_errors,
                                     observed=observed, expected_observed=len(expected) * observations)
    share = stats["equal_model_ratios"]
    gates = dict(G_mean=bool(share and .20 <= share["G"] <= .30),
                 R_mean=bool(share and .18 <= share["R"] <= .22),
                 R_cap=bool(stats["R_max"] is not None and stats["R_max"] <= .275),
                 all_65_models=len(stats["models"]) == 65)
    status = ("FAIL" if identity_errors or failures else "PROGRESS_ONLY") if args.quick else ("PASS" if completeness == "PASS" and all(gates.values()) else "FAIL")
    args.output.mkdir(parents=True, exist_ok=False)
    parts = write_partitioned(args.output, manifests)
    failed_parts = write_partitioned(args.output, failures, prefix="failed_installations")
    summary = dict(status=status, completeness_status=completeness,
                   mode="receipt_only_progress" if args.quick else "full_checksums_and_npz_readback",
                   physics_recomputed=False, dataset_modified=False, started_utc=started_utc,
                   workers=args.workers, aggregation_order="frozen manifest model/slot order",
                   finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_s=time.perf_counter() - started,
                   dataset=str(args.dataset), source_root=str(args.source_root), code_commit=args.code_commit,
                   code_commit_source="Compared with production run identity and DEPLOYMENT_MANIFEST; release file checksums verified",
                   deployment_manifest=deployment,
                   run_identity_sha256=sha256(run_identity_path) if run_identity_path.exists() else None,
                   run_identity=run_identity, run_identity_errors=identity_errors,
                   protocol_sha256=runtime.protocol_hash, manifest_sha256=runtime.manifest_hash,
                   generator_sha256=runtime.version_hash, audit_script_sha256=sha256(Path(__file__)),
                   expected_generation_fingerprint=fingerprint,
                   expected_installations=len(expected), valid_installations=len(records),
                   expected_conditions=len(expected) * conditions, actual_conditions=len(records) * conditions,
                   expected_observations=len(expected) * observations, actual_observations=observed,
                   bytes=sum(row["bytes"] for row in by_role.values()), bytes_scope="NPZ files, excluding receipts/reports",
                   missing_count=len(inventory["missing"]), extra_count=len(inventory["extra"]),
                   failure_count=len(failures), missing_preview=inventory["missing"][:20], extra_directories=inventory["extra"],
                   uncommitted_temporary_directories=incomplete, expected_roles=dict(expected_roles), roles=dict(by_role),
                   physical_receipt_summary=physical, source_gates=gates, source_statistics=stats,
                   episode_budget_checks=episode_checks,
                   bootstrap=dict(resamples=0 if args.quick else args.bootstrap, seed=args.bootstrap_seed,
                                  unit="installation within each model; percentile 95% interval"),
                   uncertainty_note="Finite installation bootstrap intervals are reported, not forced below the point-estimate hard cap.",
                   real_UR5_note="No new real-data calibration; prior accepted UR5 evidence is retained separately.",
                   manifest_parts=parts, failure_parts=failed_parts)
    write_json(args.output / "production_audit_summary.json", summary)
    model_rows = []
    for model, value in stats["models"].items():
        request = next(row for row in expected.values() if row["model"] == model)
        interval = value["R_bootstrap_95pct"] or [None, None]
        model_rows.append(dict(model=model, fk_signature=request["fk_signature"], structure=request["structure"],
                               partition=runtime.assets[model][0]["partition"], installations=value["installations"],
                               **{source + "_ratio": value["ratios"][source] for source in SOURCES},
                               **{source + "_energy_mm2": value["energy_mm2"][source] for source in SOURCES},
                               **{source + "_rms_mm": value["source_rms_mm"][source] for source in SOURCES},
                               R_ci_low=interval[0], R_ci_high=interval[1],
                               R_cap_pass=value["ratios"]["R"] <= .275, G_below_5pct=value["ratios"]["G"] < .05))
    write_csv(args.output / "production_model_statistics.csv", model_rows)
    write_csv(args.output / "production_split_statistics.csv",
              [dict(role=role, expected_installations=expected_roles[role], **by_role[role]) for role in sorted(expected_roles)])
    text = ["# G/E/R v5.3.2 正式生产审计", "", f"状态：**{status}**；完整性状态：{completeness}。",
            "本程序仅审计已保存数据，没有重新生成、修改或删除数据。",
            "本报告为收据进度快照，未检查 NPZ 内容，不能作为完成验收。" if args.quick else
            "已按冻结清单检查安装收据、参数与种子、三个 NPZ 的 SHA-256，以及既有生成器的分片读回和标签闭合检查。对存储构型重建同场索引，检查等价构型、近邻、逆解分组隔离、两折、三档重复及13档嵌套支持预算。",
            "", f"数据目录：`{args.dataset}`", f"代码提交：`{args.code_commit}`",
            f"协议 SHA-256：`{runtime.protocol_hash}`", f"清单 SHA-256：`{runtime.manifest_hash}`", "",
            f"有效安装 {len(records):,}/{len(expected):,}；工况 {len(records) * conditions:,}；原始观测 {observed:,}。",
            f"缺失 {len(inventory['missing'])}；异常 {len(failures)}；额外目录 {len(inventory['extra'])}；未提交临时目录 {len(incomplete)}。",
            f"NPZ 字节合计：{summary['bytes']:,}。每个预期安装均记录在分段 JSONL 清单中。", ""]
    if share:
        text += [f"型号内先汇总能量、再等权平均：G/E/R = {share['G']:.4%}/{share['E']:.4%}/{share['R']:.4%}。",
                 f"全部观测能量汇总 R = {stats['observation_pooled_ratios']['R']:.4%}；安装比例平均 R = {stats['mean_installation_ratios']['R']:.4%}。",
                 f"最大型号 R = {stats['R_max']:.4%}（{stats['R_max_model']}）。",
                 f"型号 R 位置 RMS：最小 {stats['R_min_rms_mm']:.6f} mm，最大 {stats['R_max_rms_mm']:.6f} mm。",
                 "逐型号结果及安装重采样置信区间见 production_model_statistics.csv。"]
    text += ["", "真实 UR5 量级沿用已验收证据，本次未重复定标。报告中的置信区间不会替代或放宽 27.5% 的型号点估计上限。",
             "正式安装来源能量比例若未通过，保持数据和参数原样并记录异常，不做事后重标定。",
             "代码提交与生产启动回执和部署清单交叉核对；部署清单中声明的文件 SHA-256 同时核验。"]
    (args.output / "PRODUCTION_COMPLETION_REPORT.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
    print(json.dumps(dict(status=status, valid_installations=len(records), observations=observed,
                          missing=len(inventory["missing"]), failures=len(failures), report=str(args.output)), ensure_ascii=False))
    return 0 if status in ("PASS", "PROGRESS_ONLY") else 1


if __name__ == "__main__":
    raise SystemExit(main())
