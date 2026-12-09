"""Add an independently seeded diagnostic batch for estimates whose CI crosses the limit."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from production_acceptance import model_stats
from production_generator import Runtime, initialize, read_json, run_job, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-root", "protocol", "manifest", "input", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = read_json(args.input / "acceptance.json")
    rows = read_json(args.input / "diagnostic_receipts.json")
    rt = Runtime(args.source_root, args.protocol, args.manifest)
    if report["protocol_sha256"] != rt.protocol_hash or report["generator_sha256"] != rt.version_hash:
        raise ValueError("Supplemental run must use the accepted candidate and generator")
    names = [name for name, model in report["models"].items() if model["R_interval"][1] > .275]
    start = max(row["request"]["slot"] for row in rows) + 1
    jobs = [(name, slot, args.output, True) for name in names for slot in range(start, start + 16)]
    before = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(args.source_root, args.protocol, args.manifest)) as pool:
        observations = list(pool.map(run_job, jobs))
    failed = [row for row in observations if "error" in row]
    if failed:
        write_json(args.output / "failures.json", failed)
        raise RuntimeError("Supplemental validation failed")
    rows.extend(observations)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["request"]["model"]].append(row)
    models = {name: model_stats(group) for name, group in grouped.items()}
    largest = max(models, key=lambda name: models[name]["R"])
    smallest = min(models, key=lambda name: models[name]["G"])
    shares = {key: float(np.mean([row[key] for row in models.values()])) for key in ("G", "E", "R")}
    r_energy = sum(row["energy_mm2"]["R"] for row in rows)
    total_energy = sum(sum(row["energy_mm2"].values()) for row in rows)
    elapsed = time.perf_counter() - before
    report.update(models=models, shares=shares, R_max_model=largest, G_min_model=smallest,
                  R_observation_weighted=r_energy / total_energy, installs=len(rows),
                  observations=sum(row["observations"] for row in rows),
                  production_started=False, bytes=sum(row["bytes"] for row in rows),
                  elapsed_s=report["elapsed_s"] + elapsed,
                  additional=dict(models=names, start=start, installs=len(observations),
                                  seconds=elapsed, workers=args.workers))
    report["gates"].update(G_mean=.20 <= shares["G"] <= .30, R_mean=.18 <= shares["R"] <= .22,
                           R_cap=models[largest]["R"] <= .275)
    report["status"] = "AWAITING_OWNER_APPROVAL" if all(report["gates"].values()) else "BLOCKED"
    write_json(args.output / "acceptance.json", report)
    write_json(args.output / "diagnostic_receipts.json", rows)
    print(report["status"], shares, largest, models[largest]["R"],
          {name: models[name]["R_interval"] for name in names}, flush=True)


if __name__ == "__main__":
    main()
