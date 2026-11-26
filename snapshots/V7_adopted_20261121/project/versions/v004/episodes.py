"""Sample episodes from independently split physical scenes, using the project adapter."""
import hashlib
import importlib.util
import json
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "sources").is_dir())
DATA = next((ROOT / "sources").glob("03_*"))
ADAPTER_PATH = Path(__file__).with_name("adapter_snapshot.py")
if not ADAPTER_PATH.is_file():
    ADAPTER_PATH = next(DATA.rglob("build_tasks.py"))
spec = importlib.util.spec_from_file_location("scene_task_adapter", ADAPTER_PATH)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
PROFILES = ("full","scene_hidden","load_hidden","position_only","mixed","orientation_hidden")
WEIGHTS = (20,20,10,25,15,10)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def inventory():
    index = {}
    production = ROOT/"production"
    for report in sorted((production/"receipts").glob("*.json")):
        receipt = json.loads(report.read_text())
        plan = receipt["plan"]
        name = plan["physical_instance_id"]
        scene = json.loads((production/"scenes"/(name+".json")).read_text())
        if name in index or name != scene["scene_id"]:
            raise ValueError("Inconsistent or duplicate physical instance")
        index[name] = dict(root=str(production), model=scene["robot_model"],
                           split=plan["evaluation_splits"]["seen_model_scene_holdout"],
                           csv_hash=scene["data_sha256"], records=scene["rows"], kind="production",
                           brand=plan["brand"], family=plan["family"], kinematic_group=plan["kinematic_group"],
                           evaluation_splits=plan["evaluation_splits"], receipt_sha256=sha(report))
    return index

class Episodes:
    def __init__(self, manifest, split):
        self.entries = {k:v for k,v in manifest.items() if v["split"] == split}
        self.by_model = defaultdict(list)
        for name, entry in self.entries.items():
            self.by_model[entry["model"]].append(name)
        self.split = split

    @lru_cache(maxsize=12)
    def load(self, name):
        entry = self.entries[name]
        root = Path(entry["root"])
        model = entry["model"]
        if entry["kind"] == "v4":
            models = json.loads((root/"robot_models.json").read_text())
        else:
            models = {model: json.loads((root/"models"/(model+".json")).read_text())}
        data = adapter.read_scene(root, root/"scenes"/(name+".json"), models)
        if data[0]["data_sha256"] != entry["csv_hash"]:
            raise ValueError("Manifest fingerprint mismatch")
        return data, adapter.pose_groups(data[2],data[3],0.5)

    def task(self,name,seed,budget,n_query,episode,profile):
        data, groups = self.load(name)
        task = adapter.make_task(data, groups, self.split, seed, budget, n_query, episode, profile, .5)
        nominal = task["inputs"]["scene"]["robot_nominal"]
        calibrated = nominal_structure(nominal["robot_model"])
        for key in ("joint_axes_at_zero", "joint_origins_at_zero_mm", "nominal_tcp_at_zero_position_mm", "nominal_tcp_at_zero_wxyz"):
            nominal[key] = calibrated[key]
        return task

@lru_cache(maxsize=64)
def nominal_structure(model):
    path = ROOT / "production" / "nominal_native" / (model+".json")
    calibrated = json.loads(path.read_text())
    if calibrated["robot_model"] != model or calibrated["validation_pose_count"] < 1:
        raise ValueError(f"Incomplete nominal kinematics: {model}")
    return calibrated

def balanced_installations(entries, rng):
    """Walk each training installation once, interleaving robots from different brands."""
    from collections import deque
    by_brand = defaultdict(lambda: defaultdict(list))
    for name, entry in entries.items():
        by_brand[entry["brand"]][entry["model"]].append(name)
    brands = list(by_brand)
    rng.shuffle(brands)
    brand_queues = {}
    for brand in brands:
        model_pools = list(by_brand[brand].values())
        rng.shuffle(model_pools)
        for pool in model_pools:
            rng.shuffle(pool)
        brand_queues[brand] = deque(model_pools)
    queue = deque(brands)
    while queue:
        brand = queue.popleft()
        models = brand_queues[brand]
        pool = models.popleft()
        yield pool.pop()
        if pool:
            models.append(pool)
        if models:
            queue.append(brand)
