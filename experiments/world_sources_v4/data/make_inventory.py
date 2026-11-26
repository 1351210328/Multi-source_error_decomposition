"""Build the frozen world-only index and file-level source projection."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
STRICT = PROJECT / "production/strict_v1"
STANDARD = STRICT / "freeze_audit_v1/standard4300.jsonl"
PAIRS = PROJECT / "experiments/source_refinement_v3/pairs"
SOURCES = {"standard": STRICT, "strict_pilot": STRICT, "legacy": PROJECT / "production",
           "paired": PAIRS / "native", "fresh": PAIRS / "fresh", "historical_e2": PROJECT / "production/e2_v1"}
SUFFIXES = {"data": (".csv",), "scenes": (".json",), "receipts": (".json",), "fast_cache": (".json", ".npz")}
GEOMETRY = ("models", "nominal_native")


def read(path):
    return json.loads(path.read_bytes())


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def atomic(path, blob):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, path)


def project(src, dest):
    if dest.is_symlink():
        if dest.resolve() != src.resolve():
            raise ValueError(f"Conflicting dataset link: {dest}")
    elif not dest.exists():
        dest.symlink_to(os.path.relpath(src, dest.parent))


def main():
    raw = STANDARD.read_bytes()
    if digest(raw) != "de7e2b38b5f3bcb4617636d420fb793d7d922e0b653f1d752d2191e8445d8762":
        raise ValueError("Frozen standard cohort changed")
    standard = {r["physical_id"]: r for r in map(json.loads, raw.splitlines())}
    accepted = {i: role for role in ("train", "development", "blind") for i in read(PAIRS / ("population_" + role + ".json"))["accepted_ids"]}
    e2 = {v["id"]: role for role, name in (("development", "development"), ("test", "test_locked"))
          for line in (SOURCES["historical_e2"] / (name + "_paired.jsonl")).read_bytes().splitlines()
          for v in json.loads(line)["interventions"]}
    all_rows = []
    for name, root in SOURCES.items():
        dest = HERE / "physical" / name
        for folder in (*SUFFIXES, *GEOMETRY):
            (dest / folder).mkdir(parents=True, exist_ok=True)
        for folder in GEOMETRY:
            for f in (root / folder).glob("*.json"):
                project(f, dest / folder / f.name)
        files = sorted((root / "receipts").glob("phys_*.json"))
        for receipt in files:
            i = receipt.stem
            if name in ("standard", "strict_pilot") and ((i in standard) != (name == "standard")):
                continue
            seal = read(receipt)
            plan, dataset = seal["plan"], seal["dataset"]
            meta = read(root / "fast_cache" / (i + ".json"))
            ds = {"raw": dataset["sha256"], "cache_npz": meta["artifact_sha256"],
                  "scenes": meta["scene_config_sha256"], "physical_receipt": digest(receipt.read_bytes()),
                  "fast_cache": digest((root / "fast_cache" / (i + ".json")).read_bytes())}
            if name == "standard" and any(standard[i]["digests"][key] != val for key, val in ds.items()):
                raise ValueError(f"Frozen source hash mismatch for {i}")
            if name == "standard":
                role = plan["evaluation_splits"]["seen_model_scene_holdout"]
            elif name == "paired":
                role = accepted[i]
            elif name == "fresh":
                role = "blind"
            elif name == "historical_e2":
                role = e2.get(i, "archive_only")
            else:
                role = "archive_only"
            for folder, endings in SUFFIXES.items():
                for ending in endings:
                    src = root / folder / (i + ending)
                    if not src.is_file():
                        raise ValueError(str(src))
                    project(src, dest / folder / src.name)
            all_rows.append(dict(physical_id=i, parent_fixed_scene_id=plan.get("parent_fixed_scene_id", i),
                                 paired_parent_id=plan.get("paired_parent_id"), mechanism=plan.get("mechanism"),
                                 family=plan["family"], brand=plan["brand"], robot_model=dataset["robot_model"],
                                 rows=dataset["rows"], collection=name, role=role, coordinate_frame="world",
                                 splits=plan["evaluation_splits"], digests=ds))
    if len(set(r["physical_id"] for r in all_rows)) != len(all_rows):
        raise ValueError("Identity appears in multiple datasets")
    if sum(r["collection"] == "standard" for r in all_rows) != 4300:
        raise ValueError("Standard inventory incomplete")
    blob = b"".join(json.dumps(r, sort_keys=True, separators=(",", ":")).encode() + b"\n" for r in all_rows)
    atomic(HERE / "world_manifest.jsonl", blob)
    atomic(HERE / "world_manifest.sha256", (digest(blob) + "\n").encode())
    print(len(all_rows), digest(blob), flush=True)


if __name__ == "__main__":
    main()
