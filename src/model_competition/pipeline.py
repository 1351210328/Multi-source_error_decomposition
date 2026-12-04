"""Join a recorded full A fit, launch three seeds and physics, then score all models."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

from src.models.ger_v0.data import ROOT, json_read
from src.models.ger_v0.train import write_json


def join_baseline(run):
    records = list((run / "logs/A").glob("*/start.json"))
    if len(records) != 1:
        raise ValueError("Expected exactly one recorded baseline")
    finish = records[0].with_name("finish.json")
    while not finish.exists():
        time.sleep(30)
    if json_read(finish)["status"] != "PASS":
        raise RuntimeError("Baseline failed, inspect " + str(finish))
    return json_read(finish)


def launch(args, job, device=None):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="" if device is None else str(device))
    command = [sys.executable, "-B", str(ROOT / "scripts/run_recorded.py"), "--release", str(ROOT),
               "--record-directory", str(args.run / "logs" / job)]
    for config in sorted((ROOT / "configs/model_competition").glob("*.json")):
        command.extend(["--config", str(config)])
    command.extend(["--config", "configs/split_manifest_v531.json", "--", sys.executable, "-Bu",
                    "-m", "src.model_competition.run", job, "--run", str(args.run),
                    "--dataset", str(args.dataset), "--workers", str(args.workers)])
    print("Starting", job, flush=True)
    subprocess.run(command, check=True, cwd=ROOT, env=env)
    print("Finished", job, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--devices", type=int, nargs=3, required=True)
    args = parser.parse_args()
    args.run = args.run.resolve()
    args.dataset = args.dataset.resolve()
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        raise ValueError("Invalid process count")
    if any((args.run / name).exists() for name in ("B_17", "B_29", "B_43", "C", "D", "validation")):
        raise FileExistsError("Use individual job entry points for recovery")
    print("Waiting for baseline", flush=True)
    receipt = join_baseline(args.run)
    with ThreadPoolExecutor(4) as pool:
        tasks = [pool.submit(launch, args, "physics")]
        for seed, device in zip((17, 29, 43), args.devices, strict=True):
            tasks.append(pool.submit(launch, args, f"B_{seed}", device))
        for task in tasks:
            task.result()
    launch(args, "validation")
    validation = args.run / "validation"
    reports = ROOT.parents[2] / "reports/model_competition" / args.run.name
    reports.mkdir(parents=True, exist_ok=False)
    records = [receipt]
    for name in ("B_17", "B_29", "B_43", "physics", "validation"):
        finish, = (args.run / "logs" / name).glob("*/finish.json")
        records.append(json_read(finish))
    write_json(reports / "jobs_receipt.json", records)
    for path in sorted(validation.iterdir()):
        if path.is_file() and path.suffix in (".json", ".csv") and path.stat().st_size <= 5242880:
            name = path.name if path.name in {"run_manifest.json", "training_summary.json",
                                              "validation_metrics.csv", "model_comparison.json"} else "validation_" + path.name
            with (reports / name).open("xb") as stream:
                stream.write(path.read_bytes())
    print("Reports", reports, flush=True)


if __name__ == "__main__":
    main()
