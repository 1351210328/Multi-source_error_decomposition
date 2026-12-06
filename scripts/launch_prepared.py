"""Execute a separately signed formal task from the pinned release with immutable logs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from src.model_competition.preflight import LAUNCH, ROOT, gate
from src.models.ger_v0.data import json_read
from scripts.build_full_training_manifest import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "run"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.config.resolve() != LAUNCH:
        parser.error("Canonical launch manifest required")
    signed = args.manifest.resolve(strict=True)
    config = json_read(signed)
    verify(config)
    gate(LAUNCH, config)
    if args.action == "run":
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts/run_recorded.py"),
                        "--release", str(ROOT), "--record-directory", str(signed.parent / "logs"),
                        "--config", str(LAUNCH.relative_to(ROOT)), "--config",
                        f"configs/deep_learning_competition/formal/{config['model']}.json",
                        "--", sys.executable, "-B", "-m", "src.model_competition.full_training",
                        "run", "--config", str(LAUNCH), "--manifest", str(signed)],
                       check=True, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)))


if __name__ == "__main__":
    main()
