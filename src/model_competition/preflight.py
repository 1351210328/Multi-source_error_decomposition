"""Read-only gate for the published, owner-pending formal cohort."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch

from src.models.ger_neural import NeuralCenter
from src.models.ger_v0.data import Production, REPORT, ROOT, digest, json_read
from src.models.ger_v0.train import revision
from .selection import coordinates
from .training import config_hash, load_state, versions

FORMAL = ROOT / "configs/deep_learning_competition/formal"
PREPARE_LAUNCH = FORMAL / "launch_prepare_v4.json"
LAUNCH = FORMAL / "launch_manifest.json"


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
    from .panels import partition
    from .pilot import FOLDS
    from .prepare_neural import key_hash
    groups = json_read(Path(spec["prerequisites"]) / "groups.json")
    for i, fold in enumerate(FOLDS):
        fit, held = partition(train, i-1)
        scope = json_read(Path(spec["prerequisites"]) / fold / "scope.json")
        require(key_hash(fit) == groups[fold]["fit"] == scope["fit_hash"]
                and key_hash(held) == groups[fold]["held"] == scope["held_hash"], "Fold IDs changed")
    start = perf_counter()

    def check(row):
        require(set(row.shards) == {"episodes.npz", "truth.npz", "observations.npz"}, row.directory)
        return sum(data._path(row, name).stat().st_size for name in row.shards)

    with ThreadPoolExecutor(8) as pool:
        size = sum(pool.map(check, records))
    require((size, len(records)*3) == (spec["data_bytes"], spec["shards"]), "Shard inventory changed")
    require(inventory == spec["inventory"] and digest(REPORT / "audit/production_audit_summary.json")
            == inventory["audit"], "Audit identity changed")
    test_ids = {"Test-ID": [], "Test-OOD": []}
    for part in sorted((REPORT / "audit").glob("installation_manifest-*.jsonl")):
        with part.open() as stream:
            for item in map(json.loads, stream):
                if item["status"] == "VERIFIED" and item["role"] in test_ids:
                    test_ids[item["role"]].append(item["directory"])
    for role, ids in test_ids.items():
        require(len(set(ids)) == len(ids) == inventory[role]["count"]
                and config_hash(sorted(ids)) == inventory[role]["ids_sha256"], role)
    return dict(bytes=size, shards=len(records)*3, MiB_s=size / 2**20 / (perf_counter()-start),
                train=len(train), validation=len(val), overlap=0, inventory=inventory)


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
            and config["formal_config_sha256"] == task["config_sha256"]
            and config["launch_sha256"] == digest(LAUNCH) and config["gp_seal"] == spec["seal_sha256"]
            and config["preparation_commit"] == spec["preparation_commit"] and config["run_id"] == spec["run_id"]
            and config["cohort"] == {k:v["training_sha256"] for k,v in spec["tasks"].items()},
            "Signed plan differs from frozen task")


def check_b(config, spec):
    from .full_training import _checkpoint_folder
    from .pilot import FOLDS
    folder = Path(spec["tasks"]["B"]["output"])
    require(config["fallback"] == str(folder), "Unexpected fallback")
    require(config["artifacts"].get(str(folder / "v1.json")) == digest(folder / "v1.json"),
            "Unsigned B selection")
    summary = json_read(folder / "v1.json")
    require(summary["status"] == "V1_COMPLETE" and summary["model"] == "B"
            and summary["seeds"] == spec["seeds"], "Incomplete B")
    epoch = min(summary["decision"]["keep"], key=int)
    for seed in spec["seeds"]:
        files = summary["retained_artifacts"][epoch][str(seed)]
        receipt = json_read(folder / f"monitor_{int(epoch):03d}_{seed}" / "receipt.json")
        require(receipt["seed"] == seed and receipt["epoch"] == int(epoch)
                and receipt["artifacts"] == files and int(epoch) in summary["evaluated"],
                "Wrong B selection receipt")
        weights = _checkpoint_folder(files)
        for fold in FOLDS:
            path = weights / f"{fold}.pt"
            state = load_state(path)
            meta = state["identity"]
            require(weights.parent == folder and config["artifacts"][str(path)] == digest(path)
                    and state["epoch"] == int(epoch) and meta["seed"] == seed and meta["fold"] == fold
                    and meta["launch_sha256"] == digest(LAUNCH) and meta["gp_seal"] == spec["seal_sha256"]
                    and meta["run_id"] == spec["run_id"] and meta["formal_config_sha256"] == spec["tasks"]["B"]["config_sha256"]
                    and meta["graph_receipt"] == digest(Path(spec["prerequisites"]) / fold / "graph_receipt.json")
                    and meta["inputs"] == digest(Path(spec["prerequisites"]) / fold / "inputs.npz")
                    and meta["commit"] == revision() and meta["config"] == spec["tasks"]["B"]["training"],
                    "B checkpoint mismatch")


def task_queue(spec):
    require(spec["purpose"] == "formal_training" and list(sorted(spec["tasks"])) == list("BEG")
            and spec["seeds"] == [17, 29, 43] and spec["excluded"] == ["F"]
            and spec["roles"] == {"Train":"fit", "Validation":"score_only", "Test-ID":"deny",
                                  "Test-OOD":"deny"}, "Invalid queue or data roles")
    queue = []
    for kind in "BEG":
        task = spec["tasks"][kind]
        path = FORMAL / (kind + ".json")
        require(digest(path) == task["config_sha256"] and json_read(path) == task["training"]
                and config_hash(task["training"]) == task["training_sha256"], "Changed " + kind)
        require(Path(task["output"]) == Path(spec["work"]) / kind, "Output task mismatch")
        for seed in spec["seeds"]:
            queue.append(dict(model=kind, seed=seed, output=task["output"],
                              requires_B_seed=seed if kind == "G" else None,
                              status="WAIT_FOR_B_V1" if kind == "G" else "PENDING_OWNER_APPROVAL"))
    return queue


def cohort_digest(spec):
    return config_hash(dict(action="authorize_formal_training", commit=revision(), run_id=spec["run_id"],
                            launch_sha256=digest(LAUNCH), gp_seal=spec["seal_sha256"],
                            queue=task_queue(spec), test_authorized=False))


def check_outputs(spec):
    from scripts.build_full_training_manifest import verify
    root = Path(spec["work"])
    require(root.is_absolute() and root.resolve() == root and
            not any(root.is_relative_to(p) or p.is_relative_to(root) for p in
                    [Path(spec["prerequisites"]).parent, Path(spec["dataset"]), ROOT]), "Unsafe output root")
    if root.exists():
        for path in root.iterdir():
            require(path.name in spec["tasks"] and path.is_dir() and path.resolve() == path,
                    "Foreign training output: " + str(path))
            identity = json_read(path / "identity.json")
            signed = identity["config"]
            verify(signed)
            check_config(spec, signed)
            require(signed["model"] == path.name and identity["dependencies"] == versions(),
                    "Output already belongs to another run")


def verify_pin(spec):
    pin = json_read(Path(spec["execution_pin"]))
    require(pin["execution_commit"] == revision() == ROOT.name and pin["run_id"] == spec["run_id"]
            and pin["launch_sha256"] == digest(LAUNCH)
            and pin["deployment_sha256"] == digest(ROOT / "DEPLOYMENT_MANIFEST.json"),
            "Wrong pinned execution release")


def verify_prerequisites(spec):
    from src.models.ger_v0.model import Model
    from .graph_inputs import load_graph
    from .pilot import FOLDS
    from .formal import verify_artifacts

    path = ROOT / spec["seal"]
    require(digest(path) == spec["seal_sha256"], "Unreviewed GP seal")
    seal = json_read(path)
    root = Path(spec["prerequisites"])
    files = seal["files"]
    require(root.parent.name == spec["run_id"] == seal["run_id"] and seal["shared"] == "PASS"
            and seal["commit"] == spec["preparation_commit"] and seal["fingerprint"] == spec["generation"]
            and spec["gp_family"] == ["K1","A2"] and root.name == "prerequisites", "Foreign GP")
    require(len(files) == 32 and {str(p) for p in root.rglob("*") if p.is_file()} == set(files)
            and all(Path(p).resolve() == Path(p) for p in files), "Unexpected GP file set")
    verify_artifacts(files)
    complete = json_read(root / "complete.json")
    require(files[str(root / "complete.json")] == spec["complete_sha256"] and
            complete["status"] == "complete" and complete["identity"]["commit"] == seal["commit"]
            and complete["identity"]["reference"] == files[spec["reference"]]
            and complete["identity"]["dependencies"] == versions()
            and complete["identity"]["fingerprint"] == seal["fingerprint"]
            and complete["identity"]["protocol"] == digest(FORMAL / "protocol.json"), "GP completion mismatch")
    producer_config = ROOT.parent / seal["commit"] / PREPARE_LAUNCH.relative_to(ROOT)
    allowed_pins = {**files, str(producer_config): seal["launch_sha256"]}
    require(complete["hashes"].get(str(producer_config)) == seal["launch_sha256"]
            and digest(producer_config) == seal["launch_sha256"], "Producer configuration mismatch")
    for fold in FOLDS:
        folder = root / fold
        info = seal["scopes"][fold]
        require(info["scope"] == json_read(folder / "scope.json")
                and info["scope"]["fit"] == (7419 if fold == "main" else 4946), fold)
        for pins in (complete["hashes"], json_read(folder / "hashes.json")):
            require(pins and all(allowed_pins.get(p) == h for p,h in pins.items()), "Broken GP hash chain")
        base = Model.load(folder / "inputs.npz")
        load_graph(folder, base)
        for branch in ("visible", "hidden"):
            from src.models.ger_probability.geometry import CANONICAL
            cfg = base.geometry[branch]
            meta = info["kernel"][branch]
            require(cfg.get("descriptor") == meta.get("descriptor") == spec["descriptor"] == CANONICAL
                    and cfg["population_scale"] == meta["population_scale"]
                    and np.shape(cfg["population_scale"]) == (6,)
                    and np.all(np.isfinite(cfg["population_scale"])) and np.min(cfg["population_scale"]) > 0,
                    "Invalid A2 public geometry or population prior")
            k = getattr(base, branch + "_kernel")
            require(k.eta == meta["eta"] == 0.3 and np.shape(k.length) == (6,)
                    and meta["family"] == ["K1", "A2"] and np.array_equal(k.length, meta["length"])
                    and base.geometry[branch]["amplitude"] == meta["amplitudes"]["A2"], "GP law mismatch")
    return dict(files=len(files), folds=list(FOLDS), producer=seal["commit"],
                seal_sha256=spec["seal_sha256"], complete_sha256=spec["complete_sha256"])


def gate(path, config=None):
    require(path.resolve() == LAUNCH, "Only the formal manifest is accepted")
    spec = json_read(LAUNCH)
    require(spec.get("purpose") != "phase1_auto_training", "Use scripts/auto_train_phase1.py")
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
    verify_pin(spec)
    seal = verify_prerequisites(spec)
    queue = task_queue(spec)
    check_outputs(spec)
    if config is not None:
        check_config(spec, config)
        if config["model"] == "G":
            check_b(config, spec)
    data = inspect_data(spec)
    capacity = resources(spec)
    if config is not None:
        require(0 in capacity["eligible"] and capacity["ready"], "WAIT_FOR_RESOURCES")
    return dict(commit=revision(), launch_sha256=digest(LAUNCH), checked=datetime.now(timezone.utc).isoformat(),
                data=data, resources=capacity, environment=versions(), launch_authorized=False,
                test_authorized=False, cohort_sha256=cohort_digest(spec), run_id=spec["run_id"], queue=queue, prerequisites=seal,
                status="PASS" if capacity["ready"] else "WAIT_FOR_RESOURCES")
