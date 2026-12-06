"""Run a separately owner-signed task after checking the published preparation seal."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

FIT = "af9e968ec332ff33507a77d2aa5bfd3cc2cd5165"
AUDIT = "3c36a19859870183ced699e21ac66c3d95da9a1d"
PUBLICATION = Path(__file__).resolve().parents[1]
FINAL = PUBLICATION / "reports/deep_learning_pretraining_readiness/final"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "run"))
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    ready = json.loads((FINAL / "FINAL_TRAINING_READINESS.json").read_bytes())
    release = PUBLICATION.parent / FIT
    seal = FINAL / "PREPARE_HASH_MANIFEST.json"
    config = json.loads(args.manifest.read_bytes())
    kind = config["model"]
    if (kind not in ["B", "E", "G"] or config["commit"] != FIT or
            ready["status"]["READY_FOR_FULL_TRAINING"] != "PASS" or
            config.get("test_authorized") is not False or
            sha(seal) != ready["seal_sha256"] or
            sha(release / ready["launch"]) != ready["launch_sha256"] or
            sha(Path(config["prerequisites"]) / "complete.json") != ready["complete_sha256"]):
        raise ValueError("Mismatch against frozen preparation")
    env = dict(os.environ, PYTHONPATH=str(release), PYTHONDONTWRITEBYTECODE="1")
    def checked(*command):
        subprocess.run([sys.executable, "-B", *map(str, command)], cwd=release, env=env, check=True)
    signed = args.manifest.resolve(strict=True)
    checked("-m", "scripts.build_full_training_manifest", "--verify", signed)
    if args.action == "verify":
        return
    # Preserve an independent recheck receipt for each launch or resume.
    from uuid import uuid4
    control = signed.parent
    checked(PUBLICATION.parent / AUDIT / "scripts/audit_train_only.py", "--seal", seal,
            "--output", control / ("recheck_" + uuid4().hex + ".json"))
    checked("scripts/run_recorded.py", "--release", release, "--record-directory", control / "logs",
            "--config", ready["launch"], "--config", f"configs/deep_learning_competition/formal/{kind}.json",
            "--config", "configs/deep_learning_competition/formal/protocol.json",
            "--config", "configs/split_manifest_v531.json", "--", sys.executable, "-B",
            "-m", "src.model_competition.full_training", "run", "--manifest", signed)


if __name__ == "__main__":
    main()
