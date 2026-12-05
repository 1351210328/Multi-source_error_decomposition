"""Run only the registered Phase 3 jobs, one process per assigned GPU, on Linux."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def exclusive(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "history", "inputs", "prepared", "trials", "output",
                "fallback", "selection"):
        parser.add_argument("--"+key, type=Path, required=key not in ("fallback","selection"))
    parser.add_argument("--kind", choices=list("BEFG"), required=True)
    parser.add_argument("--gpu", nargs="+", type=int, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    out = args.output.resolve()
    launch = json.loads((ROOT/"DEPLOYMENT_MANIFEST.json").read_text())
    if any(out.is_relative_to(p.resolve()) for p in (ROOT,args.dataset,args.history,args.inputs,args.prepared)):
        raise ValueError("Use a new output directory")
    if (not 1 <= len(args.gpu) <= 4 or len(set(args.gpu)) != len(args.gpu)
            or min(args.gpu) < 0 or args.workers < 1 or args.kind == "G" and not args.fallback):
        raise ValueError("Invalid scheduling parameters")
    out.mkdir(parents=True)
    stage = "refine" if args.selection else "screen"
    exclusive(out/"started.json", dict(command=sys.argv, commit=launch["commit"], phase=3,
                                        model=args.kind, seed=17, stage=stage))
    args.trials.mkdir(parents=True, exist_ok=True)
    base = [sys.executable, "-B", str(ROOT/"scripts/run_recorded.py"), "--release", str(ROOT),
            "--config", "configs/deep_learning_competition/protocol.json", "--config",
            f"configs/deep_learning_competition/{args.kind}.json", "--config",
            "configs/split_manifest_v531.json", "--record-directory", str(out/"logs"), "--",
            sys.executable, "-B", "-m", "src.model_competition.pilot"]
    common = ["--kind", args.kind, "--workers", str(args.workers), "--stage", stage]
    for key in ("dataset","inputs","prepared","history","trials","selection","fallback"):
        if getattr(args, key):
            common += ["--"+key, str(getattr(args,key).resolve())]

    def invoke(action, tag, device, extra):
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   CUDA_VISIBLE_DEVICES=str(device), CUBLAS_WORKSPACE_CONFIG=":4096:8")
        command = [*base, action, *common, "--output", str(out/tag), *extra]
        subprocess.run(command, cwd=ROOT, check=True, env=env)

    def worker(position):
        gpu = args.gpu[position]
        lockpath = args.trials / f"gpu_{gpu}.lock"
        with lockpath.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for index in range(position, 4, len(args.gpu)):
                required = {"B": 2048, "E": 8192, "F": 10240, "G": 12288}[args.kind]
                while True:
                    free = subprocess.check_output(["nvidia-smi", "-i", str(gpu),
                        "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
                    if int(free) >= required:
                        break
                    time.sleep(30)
                if shutil.disk_usage(out).free < 24*2**30:
                    raise RuntimeError("Insufficient space for another trial")
                invoke("trial", f"trial{index}", gpu, ["--index",str(index)])

    status = dict(status="failed", model=args.kind, phase=3)
    try:
        with ThreadPoolExecutor(len(args.gpu)) as pool:
            list(pool.map(worker, range(len(args.gpu))))
        invoke("choose", "choice", "", ["--device", "cpu"])
        choice = json.loads((out/"choice/result.json").read_text())
        status["status"] = choice.get("status_detail","complete")
    except BaseException as error:
        status["error"] = repr(error)
        raise
    finally:
        exclusive(out/"receipt.json", status)


if __name__ == "__main__":
    main()
