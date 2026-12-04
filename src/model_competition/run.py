"""Run one fitting job or the common full Validation from published releases."""
import argparse
from pathlib import Path
import platform
import time

import numpy as np
import scipy
import torch

from src.models.ger_v0.data import BUDGETS, ROOT, Production, digest, json_read
from src.models.ger_v0.model import Model
from src.models.ger_v0.train import revision, write_json
from src.models.ger_set.model import SetModel
from src.models.ger_physics.model import PhysicsModel
from src.models.ger_joint.model import JointModel
from .controls import Control

CONFIG = ROOT / "configs/model_competition"
PROTOCOL = json_read(CONFIG / "protocol.json")
SEEDS = PROTOCOL["training_seeds"]
CHECKPOINTS = {**{f"B_{s}": "model.pt" for s in SEEDS}, "C": "model.npz", "D": "model.npz"}


def load_base(root, data):
    folder = root / "A"
    report = json_read(folder / "training.json")
    if (report["commit"] != PROTOCOL["baseline_commit"] or report["fingerprint"] != data.fingerprint
            or digest(CONFIG / "A.json") != report["config_sha256"]
            or report["train_installations"] != len(data.records("Train"))
            or any(info["installations"] != PROTOCOL["train"] for info in report["gp"].values())
            or digest(folder / "model.npz") != report["model_sha256"]
            or digest(folder / "B0.npy") != report["B0_sha256"]):
        raise ValueError("Incompatible shared Train artifact")
    scales = {k: np.asarray(v) for k, v in report["scales"].items()}
    return Model.load(folder / "model.npz"), scales, np.asarray(report["cuts"]), report


def train(data, root, job, base, scales, provenance):
    import resource
    start = time.monotonic()
    names = ["C", "D"] if job == "physics" else [job]
    for name in names:
        (root / name).mkdir(exist_ok=False)
    if job == "physics":
        from src.models.ger_physics.model import fit
        if json_read(CONFIG / "D.json") != {"inference": "joint", "prior": "C"}:
            raise ValueError("Unexpected joint prior")
        model, info = fit(data, base, scales, json_read(CONFIG / "C.json"))
        for name, value in (("C", model), ("D", model.joint())):
            value.save(root / name / CHECKPOINTS[name])
    else:
        from src.models.ger_set.train import fit
        _, info = fit(data, base, int(job.split("_")[1]), json_read(CONFIG / "B.json"),
                      root / job / CHECKPOINTS[job], scales)
    if info["train_installations"] != PROTOCOL["train"]:
        raise ValueError("Incomplete Train fit")
    for name in names:
        path = root / name
        write_json(path / "training.json", {
            **provenance, **info, "name": name, "shared_job": job,
            "elapsed_s": time.monotonic()-start, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "model_sha256": digest(path / CHECKPOINTS[name])})
    print("Train complete", names, flush=True)


def validate(data, root, base, scales, cuts, provenance, workers, output):
    from .evaluation import run
    start = time.monotonic()
    reports = {"A": json_read(root / "A/training.json")}
    candidates = {"A": Control(base, "A", base.coefficients, scales)}
    for name, filename in CHECKPOINTS.items():
        report = json_read(root / name / "training.json")
        path = root / name / filename
        if (report["name"] != name or report["base_sha256"] != provenance["base_sha256"]
                or report["fingerprint"] != data.fingerprint or report["model_sha256"] != digest(path)
                or report["train_installations"] != PROTOCOL["train"]
                or report["configs"] != provenance["configs"]):
            raise ValueError(f"Checkpoint mismatch {name}")
        reports[name] = report
        cls = {"B": SetModel, "C": PhysicsModel, "D": JointModel}[name[0]]
        candidates[name] = cls.load(path, base)
    candidates["B0"] = Control(base, "B0", np.load(root / "A/B0.npy", allow_pickle=False), scales)
    candidates["B1"] = Control(base, "B1", base.coefficients, scales)
    output.mkdir(parents=True, exist_ok=True)
    identity = {**provenance, "checkpoints": {n: r["model_sha256"] for n, r in reports.items()}}
    lock = output / "identity.json"
    if lock.exists():
        if json_read(lock) != identity:
            raise ValueError("Validation directory belongs to a different run")
    else:
        write_json(lock, identity)
        write_json(output / "training_summary.json", reports)
    selected = run(data, candidates, scales, cuts, output, PROTOCOL["panel_seed"], workers)
    write_json(output / "run_manifest.json", {
        **identity, "protocol": PROTOCOL, "validation": selected, "workers": workers,
        "elapsed_s_this_invocation": time.monotonic()-start, "directory": str(output)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["physics", "validation", *(f"B_{s}" for s in SEEDS)])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = Production(args.dataset)
    root = args.run.resolve()
    output = (args.output or root / "validation").resolve()
    if any(p.is_relative_to(d) for p in (root, output) for d in (data.root, ROOT)):
        raise ValueError("Use independent run storage")
    if (tuple(PROTOCOL["budgets"]) != BUDGETS or len(data.records("Validation")) != PROTOCOL["validation"]
            or SEEDS != [17, 29, 43] or PROTOCOL["epochs"] != 1):
        raise ValueError("Protocol mismatch")
    base, scales, cuts, report = load_base(root, data)
    provenance = dict(commit=revision(), base_sha256=report["model_sha256"], fingerprint=data.fingerprint,
                      configs={p.name: digest(p) for p in CONFIG.glob("*.json")},
                      python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      torch=str(torch.__version__))
    if args.job == "validation":
        validate(data, root, base, scales, cuts, provenance, args.workers, output)
    else:
        train(data, root, args.job, base, scales, provenance)


if __name__ == "__main__":
    main()
