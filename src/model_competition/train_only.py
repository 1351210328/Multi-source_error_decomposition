"""Produce shared Train-only inputs. No training, selection or authorization issuance."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np

from src.models.ger_v0.data import Production, digest, json_read
from src.models.ger_v0.train import revision
from .formal import verify_artifacts
from .full_training import CONFIG, _hashes
from .gp_reprepare import rebuild
from .graph_inputs import load_graph
from .panels import partition
from .pilot import FOLDS, inputs
from .preflight import PREPARE_LAUNCH as LAUNCH, release_checks, require
from .prepare_neural import key_hash
from .training import record, versions


def verify_fold(folder, fit, held):
    verify_artifacts(json_read(folder / "hashes.json"))
    base, meta = inputs(folder, fit)
    receipt = json_read(folder / "scope.json")
    require(receipt["held_hash"] == key_hash(held) and receipt["commit"] == revision()
            and receipt["launch"] == digest(LAUNCH), "Fold provenance changed")
    physics, _ = load_graph(folder, base)
    np.linalg.cholesky(physics.chol @ physics.chol.T)
    for kernel in (base.visible_kernel, base.hidden_kernel):
        require(kernel.eta == .3 and np.all((np.asarray(kernel.length) > .005) & (np.asarray(kernel.length) < 50)), "Invalid kernel")
        repeat = .7 * np.eye(3) + .3 * np.ones((3, 3))
        np.linalg.cholesky(np.kron(repeat, np.diag(kernel.scale**2)))
    require(all(k["converged"] and k["eta_fixed"] and k["installations"] == len(fit)
                for k in meta["kernel"].values()), "Invalid GP fit")


def fit_fold(index):
    spec = json_read(LAUNCH)
    data = Production(Path(spec["dataset"]))
    rows = data.records("Train")
    fit, held = partition(rows, index-1)
    folder = Path(spec["prerequisites"]) / FOLDS[index]
    if folder.exists():
        verify_fold(folder, fit, held)
        return
    temp = folder.with_name(uuid4().hex)
    temp.mkdir()
    start = perf_counter()
    print("start", folder, temp, flush=True)
    rebuild(data, fit, FOLDS[index], temp, spec)
    record(temp / "scope.json", dict(commit=revision(), run_id=spec["run_id"], seed=731,
           train_hash=key_hash(rows), fit_hash=key_hash(fit), held_hash=key_hash(held),
           fit=len(fit), held=len(held), launch=digest(LAUNCH), seconds=perf_counter()-start,
           complete_utc=datetime.now(timezone.utc).isoformat()))
    files = {str(folder / Path(k).name): v for k, v in _hashes(temp).items()}
    record(temp / "hashes.json", files)
    temp.rename(folder)
    verify_fold(folder, fit, held)
    print("verified", folder, flush=True)


def audit(data):
    rows = data.records("Train")
    groups = [partition(rows, i) for i in range(-1, 3)]
    require(len(set(r.directory for _, held in groups for r in held)) == len(rows) == 7419,
            "Invalid held coverage")
    for fit, held in groups:
        require(len(fit) in (7419, 4946) and len(set(fit_row.directory for fit_row in fit)
                & {r.directory for r in held}) == 0, "Fold overlap")
    support = [sha256() for _ in groups]
    loads = [sha256() for _ in groups]
    for n, row in enumerate(groups[0][0]):
        ge, r = data.train_labels(row)
        grid = data.grid(row)
        require(ge.shape == (400, 6, 12) and r.shape == (400, 3, 6)
                and all(np.isfinite(x).all() for x in (ge, r, grid.q, grid.loads, grid.com)),
                row.directory)
        with np.load(data._path(row, "episodes.npz"), allow_pickle=False) as archive:
            for side in (0, 1):
                indices = archive[f"fold{side}_R1_support"]
                require(len(indices) >= 512 and (indices[:, 2] == 0).all(), row.directory)
                for i in range(4):
                    if i != n % 3 + 1:
                        support[i].update(indices[:, 0].astype("<i8").tobytes())
                        loads[i].update(indices[:, :2].astype("<i8").tobytes())
                        loads[i].update(grid.loads.tobytes() + grid.com.tobytes())
    return {name:dict(support=s.hexdigest(), loads=l.hexdigest(), fit=key_hash(fit),
                      held=key_hash(held)) for name, s, l, (fit, held) in zip(FOLDS, support, loads, groups)}


def main():
    spec = json_read(LAUNCH)
    release_checks(spec)
    require(not spec["launch_authorized"] and not spec["test_authorized"]
            and spec["protocol"]["eta"] == .3 and spec["prepare_only"], "Invalid prepare scope")
    data = Production(Path(spec["dataset"]))
    require(data.fingerprint == spec["generation"], "Dataset mismatch")
    reference = Path(spec["reference"])
    require(digest(reference) == spec["reference_sha256"] and
            json_read(reference)["fingerprint"] == data.fingerprint, "Reference mismatch")
    root = Path(spec["prerequisites"])
    root.mkdir(parents=True, exist_ok=True)
    identity = dict(fingerprint=data.fingerprint, commit=revision(), protocol=digest(CONFIG),
                    reference=digest(reference), dependencies=versions())
    for name, value in (("identity", identity), ("reference", json_read(reference)),
                        ("groups", audit(data))):
        path = root / (name + ".json")
        if path.exists():
            require(json_read(path) == value, "Previous preparation differs")
        else:
            record(path, value)
    available = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:")) / 2**20
    require(available >= 12, "WAIT_FOR_PREPARATION_MEMORY")
    workers = min(4, max(1, int((available-4)//12)))
    print("available_GiB", available, "scope_workers", workers, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fit_fold, range(4)))
    files = [root / name / "hashes.json" for name in FOLDS]
    hashes = {str(p):digest(p) for p in files + [root / "groups.json", root / "reference.json",
                                                root / "identity.json", LAUNCH]}
    complete = root / "complete.json"
    if complete.exists():
        require(json_read(complete)["hashes"] == hashes, "Completion changed")
    else:
        record(complete, dict(status="complete", identity=identity, command=sys.argv, hashes=hashes))
    print("TRAIN_ONLY_SHARED", digest(complete), flush=True)


if __name__ == "__main__":
    main()
