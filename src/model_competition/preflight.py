"""Read-only gate for the published, owner-pending formal cohort."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch

from src.models.ger_neural import NeuralCenter
from src.models.ger_v0.data import Production, ROOT, digest, json_read
from src.models.ger_v0.train import revision
from .selection import coordinates
from .training import config_hash, load_state, versions

FORMAL = ROOT / "configs/deep_learning_competition/formal"
LAUNCH = FORMAL / "launch_prepare_v3.json"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def release_checks(spec):
    deployment = json_read(ROOT / "DEPLOYMENT_MANIFEST.json")
    require(ROOT.name == deployment["commit"] == revision() and
            deployment["branch"] == spec["branch"], "Wrong immutable release")
    expected = {r["path"]: r["sha256"] for r in deployment["files"]}
    actual = {str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file()}
    require(actual == set(expected) | {"DEPLOYMENT_MANIFEST.json"}, "Dirty deployment")
    for name, checksum in expected.items():
        path = ROOT / name
        require(not path.is_symlink() and path.resolve() == path and digest(path) == checksum, name)
    for name, checksum in spec["hashes"].items():
        require(expected.get(name) == checksum, "Changed frozen input: " + name)
    require(versions() == spec["environment"] and config_hash(versions()) == spec["environment_sha256"],
            "Dependency mismatch")


def inspect_data(spec):
    data = Production(Path(spec["dataset"]))
    require(data.fingerprint == spec["generation"], "Generation mismatch")
    train, val = data.records("Train"), data.records("Validation")
    records = train + val
    require(len({r.directory for r in records}) == 9539, "Duplicate installation")
    inventory = json_read(FORMAL / "inventory.json")
    for role in ("Train", "Validation"):
        rows = sorted(r.directory for r in data.records(role))
        require(config_hash(rows) == inventory[role]["ids_sha256"], role)
    start = perf_counter()

    def check(row):
        require(set(row.shards) == {"episodes.npz", "truth.npz", "observations.npz"}, row.directory)
        if row.role == "Train":
            return sum(data._path(row, name).stat().st_size for name in row.shards)
        # The read-only prepare gate checks audited Validation membership and file metadata.
        # Content SHA is enforced by Production._path on the first authorized scoring read.
        sizes = []
        for name in row.shards:
            path = data.root / row.directory / name
            require(path.resolve() == path and data.root in path.parents and path.is_file(), row.directory)
            sizes.append(path.stat().st_size)
        return sum(sizes)

    with ThreadPoolExecutor(8) as pool:
        size = sum(pool.map(check, records))
    return dict(bytes=size, shards=len(records)*3, MiB_s=size / 2**20 / (perf_counter()-start),
                train=len(train), validation=len(val), overlap=0)


def resources(spec):
    limits = spec["minimum"]
    output = Path(spec["work"])
    parent = next(p for p in output.parents if p.is_dir())
    with Path("/proc/meminfo").open() as stream:
        ram = next(int(s.split()[1]) for s in stream if s.startswith("MemAvailable:")) / 2**20
    free = shutil.disk_usage(parent).free / 2**30
    gpus = [dict(name=torch.cuda.get_device_name(i), free_MiB=torch.cuda.mem_get_info(i)[0]//2**20)
            for i in range(torch.cuda.device_count())]
    cpus = len(os.sched_getaffinity(0))
    eligible = [i for i, gpu in enumerate(gpus) if gpu["free_MiB"] >= limits["gpu_MiB"]]
    ready = bool(eligible and free >= limits["disk_GiB"] and ram >= limits["ram_GiB"]
                 and cpus >= limits["cpu"] and os.access(parent, os.W_OK))
    return dict(gpus=gpus, cpu=cpus, load=os.getloadavg(), free_ram_GiB=ram, free_disk_GiB=free,
                data_free_GiB=shutil.disk_usage(spec["dataset"]).free / 2**30,
                eligible=eligible, ready=ready)


def check_config(spec, config):
    kind = config["model"]
    require(kind in ("B", "E", "G") and config["seeds"] == [17, 29, 43]
            and config["test_authorized"] is False and not config["f_promoted"], "Invalid cohort")
    task = spec["tasks"][kind]
    require(config["training"] == json_read(FORMAL / f"{kind}.json") == task["training"]
            and config["training_sha256"] == task["training_sha256"]
            and config["output"] == task["output"] and config["dataset"] == spec["dataset"]
            and config["prerequisites"] == spec["prerequisites"]
            and config["workers"] == spec["workers"] and config["device"] == spec["device"]
            and config["reference"] == spec["reference"]
            and config["cohort"] == {k:v["training_sha256"] for k,v in spec["tasks"].items()},
            "Signed plan differs from frozen task")


def check_b(config, spec):
    from .full_training import _checkpoint_folder
    from .pilot import FOLDS
    folder = Path(spec["tasks"]["B"]["output"])
    require(config["fallback"] == str(folder), "Unexpected fallback")
    summary = json_read(folder / "v1.json")
    require(summary["status"] == "V1_COMPLETE" and summary["model"] == "B"
            and summary["seeds"] == spec["seeds"], "Incomplete B")
    epoch = min(summary["decision"]["keep"], key=int)
    for seed in spec["seeds"]:
        files = summary["retained_artifacts"][epoch][str(seed)]
        weights = _checkpoint_folder(files)
        for fold in FOLDS:
            path = weights / f"{fold}.pt"
            state = load_state(path)
            meta = state["identity"]
            require(weights.parent == folder and config["artifacts"][str(path)] == digest(path)
                    and state["epoch"] == int(epoch) and meta["seed"] == seed and meta["fold"] == fold
                    and meta["commit"] == revision() and meta["config"] == spec["tasks"]["B"]["training"],
                    "B checkpoint mismatch")


def gate(path, config=None):
    require(path.resolve() == LAUNCH, "Only the formal manifest is accepted")
    spec = json_read(LAUNCH)
    release_checks(spec)
    require(spec["launch_authorized"] is False and spec["test_authorized"] is False
            and sorted(spec["tasks"]) == list("BEG") and spec["seeds"] == [17, 29, 43],
            "Invalid authorization or queue")
    archive = ROOT / "reports/deep_learning_pretraining_readiness/phase3_short_final"
    tests = json_read(archive / "unit_test_report.json")
    require(tests["status"] == "PASS" and
            tests["cases"]["test_dl_training.Integration.test_exact_resume"] == "ok",
            "Missing checkpoint restore evidence")
    require(spec["protocol"] == json_read(FORMAL / "protocol.json")
            and digest(FORMAL / "protocol.json") == digest(FORMAL.parent / "protocol.json")
            and spec["probability"]["paired"] == "X6b" and spec["protocol"]["mode"] == "X6a"
            and spec["protocol"]["eta"] == 0.3 and spec["protocol"]["scheme"] == "C",
            "Protocol mismatch")
    require(callable(NeuralCenter) and coordinates(np.ones((1, 13, 14)), [1]).shape == (1, 196),
            "Model or selector unavailable")
    if config is None:
        from scripts.build_full_training_manifest import preflight
        work = Path(spec["work"])
        if work.exists():
            root = Path(spec["prerequisites"])
            require(set(work.iterdir()) == {root} and root.parent == work and not root.is_symlink(),
                    "Unexpected files in the prepared training output")
            from .formal import verify_artifacts
            complete = json_read(root / "complete.json")
            require(complete["status"] == "complete" and complete["identity"]["commit"] == revision(),
                    "Incomplete or foreign prerequisites")
            verify_artifacts(complete["hashes"])
            for fold in ("main", "shadow0", "shadow1", "shadow2"):
                verify_artifacts(json_read(root / fold / "hashes.json"))
        replay = preflight(FORMAL / "plan_prepare_v3.json")
        for kind, task in replay["tasks"].items():
            task.pop("approval_sha256", None)
            require(task["training"] == json_read(FORMAL / f"{kind}.json"), kind)
        require(replay["tasks"] == spec["tasks"] and replay["seeds"] == spec["seeds"], "Evidence drift")
    else:
        check_config(spec, config)
        if config["model"] == "G":
            check_b(config, spec)
    data = inspect_data(spec)
    capacity = resources(spec)
    if config is not None:
        require(0 in capacity["eligible"] and capacity["ready"], "WAIT_FOR_RESOURCES")
    return dict(commit=revision(), launch_sha256=digest(LAUNCH), checked=datetime.now(timezone.utc).isoformat(),
                data=data, resources=capacity, environment=versions(), launch_authorized=False,
                test_authorized=False, verified_files=replay["verified_files"] if config is None else None,
                status="PASS" if capacity["ready"] else "WAIT_FOR_RESOURCES")
