"""Train another seed on the exact source and physical split of a saved run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch

root = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--parent-run", required=True)
parser.add_argument("--run", required=True)
args, remaining = parser.parse_known_args()
parent = root / "runs" / args.parent_run
destination = root / "runs" / args.run
if destination.exists():
    raise FileExistsError(destination)
parent_manifest_path = parent / "physical_splits.json"
physical_manifest = json.loads(parent_manifest_path.read_text())
python_path = Path(sys.executable).resolve()
if python_path.parent.parent.name != "genshin":
    raise RuntimeError(f"Expected genshin, got {python_path}")
sys.path.insert(0, str(parent / "code"))
import train

train.inventory = lambda: physical_manifest
# train.main freezes its own code and initialization seed in the new run.
sys.argv = [str(parent / "code" / "train.py"), "--run", args.run, *remaining]
record = {
    "parent_code": str(parent / "code"),
    "physical_split_sha256": hashlib.sha256(parent_manifest_path.read_bytes()).hexdigest(),
    "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "python": sys.executable, "python_version": sys.version, "torch": str(torch.__version__),
    "torch_path": torch.__file__, "torch_cuda_build": torch.version.cuda, "command": sys.argv}
print(json.dumps(record), flush=True)
try:
    train.main()
finally:
    if destination.is_dir():
        (destination / "runtime.json").write_text(json.dumps(record, indent=2) + "\n")
