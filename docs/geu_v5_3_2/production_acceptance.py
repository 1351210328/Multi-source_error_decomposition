"""Independent full-grid and UR5 acceptance, with a bounded engineering pilot."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from production_generator import (Runtime, digest, generate_installation, generate_physics,
                                  initialize, installation_seed, model_input, read_json,
                                  run_job, validate_shard, write_json)


def stats(norm):
    return dict(RMS=float(np.sqrt(np.mean(norm ** 2))),
                **{f"P{k}": float(np.percentile(norm, k)) for k in (50, 90, 95)})


def ur5(runtime, source, start=22000, count=12):
    from geu_v5.installation import LOADS, rigid

    asset, _ = runtime.assets["UR5"]
    if asset["path"] != "UniversalRobots/ur5/ur5.usd":
        raise ValueError("UR5 real anchor must use the specified nominal asset")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 727:
        raise ValueError("Expected all 727 UR5 commands")
    q = np.deg2rad([[float(row[str(j)]) for j in range(1, 7)] for row in rows])
    position = np.array([[float(row[k]) for k in "xyz"] for row in rows])
    actual = np.array([[float(row[k + "-real"]) for k in "xyz"] for row in rows])
    target = stats(np.linalg.norm(actual - position, axis=1))
    case = runtime.case("UR5", start)
    nominal = rigid(q, case.chain, case.chain["before"])
    # The USD base faces the opposite XY direction. Audit on nominal records only.
    yaw = np.diag([-1, -1, 1])
    unaligned = np.linalg.norm(1000 * nominal[:, :3, 3] - position, axis=1)
    aligned = np.linalg.norm(1000 * nominal[:, :3, 3] @ yaw.T - position, axis=1)
    # Predeclared centered load hypotheses: 10%, 25%, and 50% of rated load.
    hypotheses = ("light_0.5kg", "medium_1.25kg", "upper_2.5kg")
    aggregates = defaultdict(list)
    per_installation = []
    for slot in range(start, start + count):
        case = runtime.case("UR5", slot)
        if not np.allclose(LOADS[[1, 2, 3]] * case.rating, [.5, 1.25, 2.5]):
            raise ValueError("Unexpected UR5 calibrated load levels")
        _, _, _, diag, _, _, delta = generate_physics(
            runtime, case, q, installation_seed("independent UR5", case.signature, slot, "R"))
        per_load = {}
        for label, column in zip(hypotheses, (1, 2, 3), strict=True):
            values = np.linalg.norm(delta[:, column], axis=-1).reshape(-1)
            per_load[label] = stats(values)
            aggregates[label].append(values)
        per_installation.append(dict(slot=slot, stats=per_load, static=diag))
    scenarios = {}
    primary = np.concatenate(aggregates[hypotheses[1]] + aggregates[hypotheses[2]])
    for name, values in {name: np.concatenate(rows) for name, rows in aggregates.items()}.items():
        scenarios[name] = stats(values)
    scenarios["primary_equal_medium_upper"] = stats(primary)
    deviation = {key: scenarios["primary_equal_medium_upper"][key] / value - 1
                 for key, value in target.items()}
    return dict(raw_sha256=digest(source), rows=len(rows), target_mm=target, scenarios_mm=scenarios,
                primary_relative_error=deviation, pass_20pct=all(abs(v) <= .2 for v in deviation.values()),
                nominal_unaligned_mm=stats(unaligned), nominal_aligned_mm=stats(aligned),
                nominal_audit_pass=bool(np.percentile(aligned, 95) <= 2),
                per_installation=per_installation)


def model_stats(rows):
    energy = np.array([[row["energy_mm2"][key] for key in ("G", "E", "R")] for row in rows])
    mean = energy.mean(axis=0)
    ratios = mean / mean.sum()
    rng = np.random.default_rng(532022)
    boot = energy[rng.integers(len(rows), size=(3000, len(rows)))].mean(axis=1)
    interval = np.percentile(boot[:, 2] / boot.sum(axis=1), [2.5, 97.5])
    return dict(installations=len(rows), G=float(ratios[0]), E=float(ratios[1]), R=float(ratios[2]),
                energy_mm2=mean.tolist(), R_interval=interval.tolist(),
                R_rms_mm=float(np.sqrt(mean[2])))


def pilot(runtime, output):
    import tempfile
    output.mkdir(parents=True, exist_ok=True)
    name, slot = "UR5", 23000
    before = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=output) as a, tempfile.TemporaryDirectory(dir=output) as b:
        a, b = Path(a), Path(b)
        try:
            generate_installation(runtime, name, slot, a, failure=True)
        except RuntimeError as exc:
            if str(exc) != "Injected failure before shard commit" or any(a.iterdir()):
                raise
        else:
            raise AssertionError("Fault injection did not fail")
        receipt = generate_installation(runtime, name, slot, a, resume=True)
        again = generate_installation(runtime, name, slot, b)
        resumed = generate_installation(runtime, name, slot, a, resume=True)
        assert receipt["shards"] == again["shards"] == resumed["shards"]
        path = next(a.iterdir())
        validate_shard(path)
        query = model_input(path, 0, 3, 512, support=False)
        support = model_input(path, 0, 3, 512, support=True)
        assert set(query) == {"q_cmd_rad", "nominal_pose_m", "episode_sweep"}
        assert set(support) == set(query) | {"obs_pose_m"} and len(support["episode_sweep"]) == 512
        assert not ({tuple(q) for q in support["q_cmd_rad"]} & {tuple(q) for q in query["q_cmd_rad"]})
        with (path / "observations.npz").open("ab") as stream:
            stream.write(b"corruption")
        try:
            generate_installation(runtime, name, slot, a, resume=True)
        except ValueError as exc:
            if "checksum changed" not in str(exc):
                raise
        else:
            raise AssertionError("Corrupt committed shard was accepted")
    return dict(status="PASS", elapsed_s=time.perf_counter() - before, determinism=True,
                recovery=True, corrupt_resume_rejected=True, hidden_truth_isolation=True,
                checksums=receipt["shards"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source-root", "protocol", "manifest", "raw-ur5", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--start", type=int, default=21000)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--extra-slots", type=int, default=8)
    parser.add_argument("--ur5-start", type=int, default=22000)
    parser.add_argument("--ur5-slots", type=int, default=12)
    args = parser.parse_args()
    if (min(args.start, args.ur5_start) < 200 or not 4 <= args.slots <= 16
            or not 0 <= args.extra_slots <= 16 or not 8 <= args.ur5_slots <= 32):
        parser.error("Acceptance requires bounded independent diagnostic slots")
    args.output.mkdir(parents=True, exist_ok=True)
    runtime = Runtime(args.source_root, args.protocol, args.manifest)
    report = dict(host=platform.node(), python=sys.version, numpy=np.__version__,
                  generator_sha256=runtime.version_hash, manifest_sha256=runtime.manifest_hash,
                  protocol_sha256=runtime.protocol_hash, production_started=False)
    report["pilot"] = pilot(runtime, args.output)
    report["ur5"] = ur5(runtime, args.raw_ur5, args.ur5_start, args.ur5_slots)
    write_json(args.output / "acceptance_progress.json", report)
    from production_generator import mappings
    mappings(runtime, args.output)
    output = args.output / "diagnostic_shards"
    output.mkdir(exist_ok=True)
    started = time.perf_counter()
    results, failures = defaultdict(list), []

    def collect(pool, names, slots):
        jobs = [(name, slot, output, True) for name in names for slot in slots]
        for row in pool.map(run_job, jobs):
            if "error" in row:
                failures.append(row)
                print(row, flush=True)
            else:
                results[row["request"]["model"]].append(row)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(args.source_root,args.protocol,args.manifest)) as pool:
        collect(pool, runtime.assets, range(args.start, args.start + args.slots))
        near = [name for name, rows in results.items() if len(rows) == args.slots
                and (model_stats(rows)["R"] >= .245 or model_stats(rows)["R_interval"][1] >= .275)]
        print(f"Initial installs: {sum(map(len,results.values()))}; added validation models: {len(near)}", flush=True)
        collect(pool, near, range(args.start + args.slots, args.start + args.slots + args.extra_slots))
    models = {name: model_stats(rows) for name, rows in results.items()}
    field = list(models.values())
    shares = {key: float(np.mean([m[key] for m in field])) for key in ("G", "E", "R")}
    largest = max(models, key=lambda name: models[name]["R"])
    smallest = min(models, key=lambda name: models[name]["G"])
    receipts = [row for rows in results.values() for row in rows]
    total_energy = np.sum([row["energy_mm2"]["R"] for row in receipts])
    all_energy = np.sum([sum(row["energy_mm2"].values()) for row in receipts])
    report.update(models=models, shares=shares, R_max_model=largest, G_min_model=smallest,
                  R_observation_weighted=float(total_energy / all_energy),
                  installs=len(receipts), observations=sum(row["observations"] for row in receipts),
                  expanded_models=near, failures=failures, workers=args.workers,
                  elapsed_s=time.perf_counter() - started,
                  bytes=sum(row["bytes"] for row in receipts))
    report["gates"] = dict(
        coverage=len(models) == 65 and not failures and all(m["installations"] >= args.slots for m in field),
        UR5=report["ur5"]["pass_20pct"] and report["ur5"]["nominal_audit_pass"],
        G_mean=.20 <= shares["G"] <= .30,
        R_mean=.18 <= shares["R"] <= .22,
        R_cap=models[largest]["R"] <= .275)
    report["status"] = "AWAITING_OWNER_APPROVAL" if all(report["gates"].values()) else "BLOCKED"
    write_json(args.output / "acceptance.json", report)
    write_json(args.output / "diagnostic_receipts.json", receipts)
    print({k: report[k] for k in ("status", "gates", "shares", "installs", "elapsed_s")}, flush=True)


if __name__ == "__main__":
    main()
