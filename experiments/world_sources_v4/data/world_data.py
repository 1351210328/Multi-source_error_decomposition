"""World-frame scene access. Public predictors consume task.inputs exclusively."""
import hashlib
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
COLLECTIONS = ("standard", "strict_pilot", "legacy", "paired", "fresh", "historical_e2")
SPLITS = ("train", "development", "calibration", "test")


@lru_cache(maxsize=1)
def inventory():
    path = HERE / "world_manifest.jsonl"
    expected = (HERE / "world_manifest.sha256").read_text().strip()
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("World inventory hash mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    result = {row["physical_id"]: row for row in rows}
    if len(result) != len(rows) or any(r["coordinate_frame"] != "world" for r in rows):
        raise ValueError("World inventory identity or frame invalid")
    return result


def scene_ids(split):
    if split not in SPLITS:
        raise ValueError("Unknown standard split")
    return tuple(fid for fid, row in inventory().items() if row["collection"] == "standard"
                 and row["splits"]["seen_model_scene_holdout"] == split)


@lru_cache(maxsize=len(COLLECTIONS))
def _reader(collection):
    # A private copy gives even the episode context builder the same sealed physical root.
    source = PROJECT / "experiments/full_coverage_v2/data/full_coverage.py"
    spec = importlib.util.spec_from_file_location("world_reader_" + collection, source)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    reader.ROOT = HERE / "physical" / collection
    records = {k: v for k, v in inventory().items() if v["collection"] == collection}
    reader._manifest = lambda: records
    return reader


def open_scene(physical_id, expected_split=None):
    """Open a standard installation. All Cartesian targets and measurements refer to the world."""
    row = inventory().get(physical_id)
    if row is None or row["collection"] != "standard":
        raise ValueError("Expected a standard world installation")
    return _reader("standard").open_scene(physical_id, "scene", expected_split)


def open_supplement(physical_id, collection, role):
    """Explicit opt-in for paired worlds and archive controls, with role guarding."""
    row = inventory().get(physical_id)
    if collection not in COLLECTIONS[1:] or row is None or (row["collection"], row["role"]) != (collection, role):
        raise ValueError("Supplementary world collection or role differs")
    return _reader(collection).open_scene(physical_id, "scene")


def episode_class(physical_id):
    """Construct support/query tasks against the same physical root as open_scene()."""
    return _reader(inventory()[physical_id]["collection"]).Episode
