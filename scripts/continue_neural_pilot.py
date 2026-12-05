"""Finish a finite Phase 3 queue from an already launched screening stage.

Only the original pilot release executes scientific jobs. Hold on unresolved
fronts. The launcher never creates owner records or submits formal training.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def decision(run, tag, commit, kind):
    stage = run / tag
    start = read(stage / "started.json")
    if start["commit"] != commit or start["model"] != kind or start["phase"] != 3:
        raise ValueError("Wrong upstream pilot")
    logs = list((run / "logs" / tag).glob("*/start.json"))
    if len(logs) != 1 or read(logs[0])["git_commit"] != commit:
        raise ValueError("Expected a unique recorded upstream run")
    finish = logs[0].with_name("finish.json")
    while not finish.exists():
        time.sleep(30)
    if read(finish)["status"] != "PASS":
        raise RuntimeError(f"Upstream failure: {tag}")
    path = stage / "choice" / "result.json"
    receipt = read(path.with_name("receipt.json"))
    if (receipt["status"] != "complete" or receipt["commit"] != commit or
            receipt["result_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError("Invalid selection receipt")
    result = read(path)
    if result["decision"]["review"]:
        print("OWNER_REVIEW", path, flush=True)
        return None
    return path


def run_queue(args):
    root, run = args.release.resolve(), args.run.resolve()
    commit = read(root / "DEPLOYMENT_MANIFEST.json")["commit"]
    if commit != root.name or not (run / "trials").is_dir():
        raise ValueError("Expected verified release and existing diagnostic run")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    inputs = ["--dataset", args.dataset, "--inputs", run/"prerequisites",
              "--prepared", run/"prep1", "--workers", str(args.workers)]
    trials = [*inputs, "--history", args.history, "--trials", run/"trials"]

    def launch(kind, tag, command, gpu=""):
        if (run/tag).exists() or (run/"logs"/tag).exists():
            raise FileExistsError(tag)
        print("START", kind, tag, flush=True)
        recorded = [sys.executable, "-B", "scripts/run_recorded.py", "--release", root,
                    "--config", "configs/deep_learning_competition/protocol.json",
                    "--config", f"configs/deep_learning_competition/{kind}.json",
                    "--config", "configs/split_manifest_v531.json",
                    "--record-directory", run/"logs"/tag, "--", sys.executable, "-B",
                    *command, "--output", run/tag]
        subprocess.run(recorded, check=True, cwd=root,
                       env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)))
        print("CLOSED", kind, tag, flush=True)

    def configure(kind, fallback):
        stage = ["scripts/run_neural_pilot_stage.py", *trials, "--kind", kind,
                 "--gpu", str(args.gpu), *fallback]
        screen = f"screen{kind}1"
        if kind == "G":
            launch(kind, screen, stage)
        chosen = decision(run, screen, commit, kind)
        if chosen is None:
            return None
        tag = f"refine{kind}1"
        launch(kind, tag, [*stage, "--selection", chosen])
        return decision(run, tag, commit, kind)

    def loo(kind, final, fallback):
        launch(kind, "loo"+kind, ["-m", "src.model_competition.loo_probe",
                                  *inputs, *fallback, "--selection", final])

    kind = args.kind
    final = configure(kind, [])
    if final is None:
        return "owner_review"
    if kind == "F":
        # Do not race the E search for a matched deterministic control.
        while not (run/"refineE1"/"started.json").exists():
            if decision(run, "screenE1", commit, "E") is None:
                return "owner_review_E"
            time.sleep(30)
        decision(run, "refineE1", commit, "E")
        with (run/"trials"/f"gpu_{args.gpu}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            launch(kind, "gateF", ["-m", "src.model_competition.anp_gate", *trials,
                                   "--run-missing", "--selection", final], args.gpu)
        status = read(run/"gateF"/"receipt.json")["status"]
        if status != "promote":
            return status
    loo(kind, final, [])
    if kind == "B":
        fallback = ["--fallback", read(final)["checkpoint"]]
        selected = configure("G", fallback)
        if selected is None:
            return "owner_review_G"
        loo("G", selected, fallback)
    return "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("run", "release", "dataset", "history"):
        parser.add_argument("--"+item, required=True, type=Path)
    parser.add_argument("--kind", required=True, choices=("B", "E", "F"))
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    if args.workers < 1 or args.gpu < 0 or not all(
            p.is_absolute() and p.is_dir() for p in (args.run, args.release, args.history, args.dataset)):
        parser.error("Require absolute paths, positive worker count and a GPU index")
    with (args.run/"trials"/f"continuation_{args.kind}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("QUEUE", args.kind, run_queue(args), flush=True)


if __name__ == "__main__":
    main()
